#! /usr/bin/env python
"""
m4_samplogs.py — M4 sample log builder and HATS database ingest

This module handles two related jobs that run together as part of the daily
m4_ingest.py pipeline:

1. Sample log files (M4_SampleLogs)
   The M4 GSPC system produces two file types after each GC sequence:
     - .xl files   pressure/flow measurements logged by the GSPC controller
     - .run-index  chromatogram names written by GCwerks (one entry per injection)

   M4_SampleLogs reads all .xl files from the MassHunter GSPC directory and
   merges them with the GCwerks .run-index using a nearest-time join (±8 min).
   The merged result is written to tab-delimited sample.log files under
   /hats/gc/m4/logs/sample.log/, one file per calendar year (e.g. "2601" for
   2026).  These log files are the human-readable record of every M4 injection:
   site, sample date, tank ID, SSV port, and GSPC pressures.

2. HATS database insertions (M4_SampleLogs + M4_Serial_Numbers)
   When run with -i / --insert, the merged DataFrame is also written to two
   HATS next-generation database tables:

   hats.ng_analysis  (one row per injection, upserted on analysis_time + inst_num)
     - analysis_time   datetime of the injection (from GCwerks .run-index)
     - run_time        datetime the GC sequence started (first injection in the run)
     - inst_num        192 (M4)
     - run_type_num    integer code for sample type (flask, std, pfp, zero, …)
     - port            SSV valve position (from .xl ssvpos)
     - port_info       tank identifier string as written in the run-index
                       (e.g. "aal-070045_Arch_A", "SX-3531", "12-1234" for PFP)
     - pair_id_num     flask pair ID for HATS flask network runs, else 0
     - flask_id        flask number within a pair, else 0
     - test_num        validated equipment test number from a T####_ label,
                       else 0; validated test labels use run_type_num=10;
                       manual assignments on unchanged unprefixed
                       labels survive reimport; sample/run types are unchanged.
                       A test flask run as an ordinary flask (no T####_ label)
                       gets its test's number from its hatsflask event after
                       the events are linked (tag_test_flask_runs)
     - ccgg_event_num  CCGG event number for PFP flasks, and for CCGG flasks run
                       as flasks under their own id (e.g. GRF firn air
                       grf_12_may_26_#C14#11), else NULL
     - flask_port      for PFP runs: the individual flask valve number extracted
                       from port_info (updated separately via update_pfp_flask_port)

   hats.ng_ancillary_data  (one row per injection, upserted on analysis_num)
     - analysis_num    FK → hats.ng_analysis.num
     - init_p / final_p / net_pressure  GSPC pressures (psi)
     - initp_rsd / finalp_rsd           pressure repeatability (%)
     - low_flow        1 if a low-flow condition was flagged, else 0
     - cryocount / loflocount           diagnostic counters from the GSPC
     - last_flow / last_vflow           final flow readings
     - pfpopen / pfpclose               PFP valve numbers opened/closed this run
     - pfp_press1/2/3                   PFP internal pressure readings
     - trap_cold / trap_hot             therm1 (cryo trap) means in deg C from the
                                        temps_*.csv files; windows come from the bd*.txt
                                        run log (cold: sample valve open to 10 s before
                                        close; hot: 8-13 min after open)

   After the ng_analysis upsert, M4_Serial_Numbers queries for any rows whose
   tank_serial_num is still NULL, extracts a key from port_info using regex
   (sx/esx pattern or first 4+-digit run), looks it up in reftank.fill, and
   writes the canonical serial number back to ng_analysis.tank_serial_num.
   A changed sample label or run type clears the old serial during upsert.
   --refresh-serials YYYY-MM-DD also rechecks existing serials for sequences
   starting on that date, including injections after midnight; only resolved
   mismatches are rewritten. Routine runs still query missing serials only.
   Test runs (run_type_num=10) are labelled with flask numbers, so for them
   only an sx tag or a token that is exactly a reftank.fill serial is used.
   This means tanks listed in tank_serial_num can be reliably linked to the
   reftank.fill metadata.

Usage:
    m4_samplogs.py            # merge and write sample.log files only
    m4_samplogs.py -i         # also insert/update hats DB tables
    m4_samplogs.py -i -d 1Y   # same, covering the past year
    m4_samplogs.py -i --all   # same, covering all data since start_date
    m4_samplogs.py -i --all --refresh-serials 2026-11-19  # repair existing serials for this run date
    m4_samplogs.py --tag-test-flasks  # tag test flasks run as flasks in all past M4 runs (once)
"""

import argparse
import pandas as pd
import re
from datetime import date, timedelta

from logos_instruments import M4_Instrument

FLASK_PAIR_LABEL_RE = re.compile(r'^(?P<flask>\d+)_?-(?P<pair>\d+)$')
# A CCGG flask id (not a HATS flask-pair label), e.g. GRF 'C14#11' or 'SIO-22'.
# Same set as the FE3 app's CCGG_FLASK_ID_RE; needs a letter or '#' so it
# never takes a bare number.
CCGG_FLASK_ID_RE = re.compile(r'^(?=.*[A-Za-z#])[A-Za-z0-9][A-Za-z0-9#_-]{0,19}$')
PFP_TANK_RE = re.compile(r'^(?P<flask>\d{1,2})-(?P<package>\d{4}|x{4})$', re.IGNORECASE)
RUN_INDEX_SAMPLE_INFO_RE = re.compile(
    r'^(?P<site>[A-Za-z0-9]{3})_?'
    r'(?P<sample_time>(?:\d{1,2}[-_])?[A-Za-z]{3}[-_][0-9]{2})_?'
    # '#' is allowed in the id for CCGG flasks such as GRF 'C14#11'
    r'#(?P<tank>[\w#-]+)$'
)
TEST_LABEL_RE = re.compile(r'^T(?P<test_num>[0-9]{4})(?:[_ -]|$)', re.IGNORECASE)


def parse_test_num(value):
    """Extract a four-digit equipment test prefix from an M4 sample label."""
    if value is None or pd.isna(value):
        return 0
    match = TEST_LABEL_RE.match(str(value).strip())
    return int(match.group('test_num')) if match else 0


def normalize_flask_pair_label(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return value

    text = str(value)
    m = FLASK_PAIR_LABEL_RE.fullmatch(text)
    if not m:
        return value

    normalized = f"{m.group('flask')}-{m.group('pair')}"
    if normalized != text:
        print(f"Warning: normalized malformed flask pair tank label {text} -> {normalized}")
    return normalized


def is_flask_pair_label(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    return FLASK_PAIR_LABEL_RE.fullmatch(str(value)) is not None


def parse_run_index_sample_info(value):
    """Parse site, sample date, and tank from an M4 run-index label."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None

    match = RUN_INDEX_SAMPLE_INFO_RE.fullmatch(str(value).strip())
    if not match:
        return None

    sample_time = pd.to_datetime(
        match.group('sample_time').replace('_', '-'),
        format='%d-%b-%y',
        errors='coerce',
    )
    return {
        'site': match.group('site'),
        'sample_time': sample_time.strftime('%y%m%d') if pd.notna(sample_time) else None,
        'tank': match.group('tank'),
    }


class M4_SampleLogs(M4_Instrument):
    
    TIME_OFFSET = 15.5   # minutes after the run starts and the press data is logged.
    RUN_TIME_GAP = 2.0   # hours. Minimum time between runs to be considered a new run.
    PFP_EVENT_MAX_LAG_DAYS = 120

    def __init__(self):
        super().__init__()
        # rglob will read all .xl files
        self.incoming_dir = self.gc_dir / 'MassHunter/GCMS/M4 GSPC Files'
        self.xlfiles = sorted(self.incoming_dir.rglob('*.xl'))
        self.merge_delta = '8 minutes'
                        
    def read_custom_xl_file(self, file_path):
        """
        Reads a tab-delimited file and pads rows with missing trailing columns.
        Renames the DataFrame columns to lowercase, removes '#' symbols,
        and renames 'date' and 'time' to 'xl_date' and 'xl_time'.
        """
        columns = [
            "Filename", "Date", "Time", "Sample#", "SSVPos", "SampType", "Net_Pressure", 
            "Init_P", "Final_P", "InitP_RSD", "FinalP_RSD", "Low_Flow", "cryocount", 
            "loflocount", "Last_flow", "Last_vflow", "pfpFlask", "pfpOPEN", "pfpCLOSE", 
            "PRESS_#1", "PRESS_#2", "PRESS_#3"
        ]
        
        data = []
        with open(file_path, 'r') as file:
            lines = file.readlines()
        
        for line in lines:
            line = line.strip()
            if not line or line.startswith("Filename"):
                continue
            
            parts = line.split('\t')
            # If there are fewer than 22 columns, pad with empty strings.
            if len(parts) < len(columns):
                parts.extend([""] * (len(columns) - len(parts)))
            # If there are extra columns, keep only the first 22.
            elif len(parts) > len(columns):
                parts = parts[:len(columns)]
            
            # Ensure the filename ends with '.xl' if non-empty
            if parts[0] and not parts[0].endswith('.xl'):
                parts[0] = parts[0] + '.xl'
                
            data.append(parts)
        
        df = pd.DataFrame(data, columns=columns)

        # A hand-edited log can leave stray spaces ("flask "), which would not match
        # the sample type lookups later and give run_type_num 0.
        df["SampType"] = df["SampType"].str.strip()

        # Convert specified columns to floats
        float_columns = [
            "Net_Pressure", "Init_P", "Final_P", "InitP_RSD", 
            "FinalP_RSD", "Last_flow", "Last_vflow",
            "cryocount", "loflocount", 
            "PRESS_#1", "PRESS_#2", "PRESS_#3"
        ]
        for col in float_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Convert Low_Flow to int (if non-empty)
        df["Low_Flow"] = df["Low_Flow"].map({"Y": 1, "N": 0})
        
        # Rename columns to lowercase and remove '#' characters.
        df.rename(columns={'PRESS_#1': 'pfp_press1', 'PRESS_#2': 'pfp_press2', 'PRESS_#3': 'pfp_press3'}, inplace=True)
        df.columns = df.columns.str.lower()
        
        # Further rename 'date' and 'time' to 'xl_date' and 'xl_time'
        df.rename(columns={"date": "xl_date", "time": "xl_time"}, inplace=True)
        
        # Retain the valve number that was opened or closed. This number is parsed
        # from the string returned by the pfp. If a valve can't be determined use -1
        mask = df['pfpopen'].str.contains('valve open', na=False)

        # Extract the digits immediately before 'F'
        # The regex (\d+)(?=F) captures one or more digits only if they are immediately followed by 'F'
        extracted = df.loc[mask, 'pfpopen'].str.extract(r'(\d+)(?=F)', expand=False)

        # Convert extracted values to integers; where extraction fails, fill with -1
        df.loc[mask, 'test'] = extracted.fillna(-1).astype(int)

        # For rows without 'valve open', set 'test' to -1
        df.loc[~mask, 'test'] = -1
        df.rename(columns={'pfpopen': 'pfpopen_org', 'test': 'pfpopen'}, inplace=True)

        mask = df['pfpclose'].str.contains('valve close', na=False)

        # Extract the digits immediately before 'F'
        # The regex (\d+)(?=F) captures one or more digits only if they are immediately followed by 'F'
        extracted = df.loc[mask, 'pfpclose'].str.extract(r'(\d+)(?=F)', expand=False)

        # Convert extracted values to integers; where extraction fails, fill with -1
        df.loc[mask, 'test'] = extracted.fillna(-1).astype(int)

        # For rows without 'valve open', set 'test' to -1
        df.loc[~mask, 'test'] = -1
        df.rename(columns={'pfpclose': 'pfpclose_org', 'test': 'pfpclose'}, inplace=True)        

        return df

    def parse_xl_datetime(self, df):
        """Parse GSPC date/time rows, including Excel fractional-day time cells."""
        dates = pd.to_datetime(df['xl_date'].astype(str), format='mixed', errors='coerce')
        times = df['xl_time'].astype(str).str.strip()

        parsed = pd.to_datetime(
            df['xl_date'].astype(str) + ' ' + times,
            format='mixed',
            errors='coerce'
        )

        numeric_times = pd.to_numeric(times, errors='coerce')
        excel_time_mask = parsed.isna() & numeric_times.notna()
        parsed.loc[excel_time_mask] = (
            dates.loc[excel_time_mask]
            + pd.to_timedelta(numeric_times.loc[excel_time_mask], unit='D')
        )

        return parsed
    
    def load_trap_temps(self):
        """ Load every temps_*.csv (therm0, therm1 every ~10 s) into one frame indexed by datetime. """
        dfs = [pd.read_csv(f, parse_dates=['datetime']) for f in sorted(self.incoming_dir.glob('temps_*.csv'))]
        if not dfs:
            return pd.DataFrame(columns=['therm0', 'therm1'])
        return (pd.concat(dfs).drop_duplicates('datetime')
                .set_index('datetime').sort_index())

    def trap_temps_for_file(self, xl_file, temps):
        """
        Compute trap_cold / trap_hot (therm1) for each injection in one GSPC run.

        The bd*.txt run log sits next to the .xl file. Each injection's events are
        followed by a record line "<path>.xl,<date>,<time>,<sample#>" whose date and
        time are exactly the .xl row's Date/Time, so that line is the join key.
          trap_cold  mean from Sample valve open to 10 s before Sample valve closed
          trap_hot   mean from 8 to 13 min after Sample valve open
        Returns {dt_xl Timestamp: (trap_cold, trap_hot)}; NaN where temps don't cover the window.
        """
        txt = xl_file.with_suffix('.txt')
        if not txt.exists() or temps.empty:
            return {}
        event_re = re.compile(r'(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+: (.*)')
        record_re = re.compile(r'\.xl,(\d{4}-\d\d-\d\d),(\d\d:\d\d:\d\d),\d+\s*$')
        out, opened, closed = {}, None, None
        with open(txt, errors='replace') as fh:
            for line in fh:
                m = event_re.match(line)
                if m:
                    msg = m.group(2).strip()
                    if msg == 'Sample valve open':
                        opened, closed = pd.Timestamp(m.group(1)), None
                    elif msg == 'Sample valve closed' and opened is not None and closed is None:
                        closed = pd.Timestamp(m.group(1))
                    continue
                m = record_re.search(line)
                if m:
                    if opened is not None and closed is not None:
                        out[pd.Timestamp(f'{m.group(1)} {m.group(2)}')] = self.trap_window_means(temps, opened, closed)
                    opened, closed = None, None
        return out

    @staticmethod
    def trap_window_means(temps, opened, closed):
        """ trap_cold / trap_hot from therm1 for one injection (NaN if the window is under-sampled). """
        def mean(start, end, expected):
            w = temps.loc[start:end, 'therm1']
            return w.mean() if len(w) >= 0.8 * expected else float('nan')
        minute = pd.Timedelta(minutes=1)
        cold_end = closed - pd.Timedelta(seconds=10)
        return (mean(opened, cold_end, (cold_end - opened).total_seconds() / 10),
                mean(opened + 8 * minute, opened + 13 * minute, 30))

    def load_all_xl_files(self):
        """ Load all .xl pressure files into a single dataframe. Drop duplicate rows. """
        dfs = []
        temps = self.load_trap_temps()
        for file in self.xlfiles:
            df = self.read_custom_xl_file(file)
            # xl files can contain mixed date formats and Excel fractional-day
            # times from cells formatted as numeric values.
            df['dt_xl'] = self.parse_xl_datetime(df)
            traps = self.trap_temps_for_file(file, temps)
            df['trap_cold'] = df['dt_xl'].map(lambda t: traps.get(t, (float('nan'),) * 2)[0])
            df['trap_hot'] = df['dt_xl'].map(lambda t: traps.get(t, (float('nan'),) * 2)[1])
            dfs.append(df)
            
        df = pd.concat(dfs, axis=0)
        df = df.dropna(subset=['dt_xl'])
        df['dt_sync'] = df['dt_xl'] + pd.Timedelta(minutes=-self.TIME_OFFSET)
        df = df.drop_duplicates(subset='dt_xl', keep='first')
        df = df.set_index('dt_xl')
        df = df.sort_index()

        return df

    def load_runindex(self):
        """ Load GCwerks .run_index file which contains the names of all chromatograms in GCwersk. """
        
        runindex = self.gc_dir / '.run-index'
        with open(runindex, "r", encoding="utf-8") as file:
            lines = file.readlines()

        # Process each line
        parsed_data = []
        for line in lines:
            line = line.strip()  # Remove leading/trailing whitespace
            line = line.replace(",", "_")  # Replace commas with underscores
            
            parts = line.split(".", maxsplit=2)  # Split into three parts
            if len(parts) == 3:
                datestamp, timestamp, info = parts
            else:
                datestamp, timestamp, info = parts[0], parts[1], ""  # Handle cases with missing fields
            
            parsed_data.append((datestamp, timestamp, info))
            
        df = pd.DataFrame(parsed_data, columns=['date', 'time', 'info'])
        df['dt_run'] = pd.to_datetime(df['date'] + df['time'], format="%y%m%d%H%M")
        df = df.set_index('dt_run')
        return df

    def merged_rundata(self, duration='2ME', save=True):
        """Merge pressure files with chromatogram file names."""
        
        # Sites with flask pairs in hats.hatsflask_pair_info (so new sites like
        # MON parse automatically), plus legacy codes that have no pairs there.
        legacy_sites = ['mko']
        valid_sites = sorted({s.lower() for s in self.LOGOS_sites} | set(legacy_sites))
        
        # Determine the start date based on the duration argument.
        if duration.lower() == 'all':
            start_date = pd.to_datetime(self.start_date, format='%Y%m%d')
        else:
            offset = pd.tseries.frequencies.to_offset(duration)
            start_date = pd.Timestamp.today() - offset
        print(f'Merging run-index and .xl files since {start_date}')
        
        # Load data and filter rows based on the start date.
        xls = self.load_all_xl_files().loc[start_date:].reset_index()
        runs = self.load_runindex().loc[start_date:].reset_index()
        
        # Merge data using an asof merge with the specified tolerance.
        mm = pd.merge_asof(
            runs,
            xls,
            left_on='dt_run',
            right_on='dt_sync',
            tolerance=pd.Timedelta(self.merge_delta),
            direction='nearest'
        ).dropna(subset=['dt_sync'])
        
        # Extract site, sample_time, and tank info from the 'info' column.
        # A label in the full site_dd_mon_yy_#id form is parsed whatever its
        # site, so CCGG flasks from sites with no HATS pairs (GRF firn air,
        # grf_12_may_26_#C14#11) keep their site and sample date.
        mask_valid = (mm['info'].str.lower().str[:3].isin(valid_sites)
                      | mm['info'].fillna('').str.strip().str.fullmatch(RUN_INDEX_SAMPLE_INFO_RE))
        extracted = mm.loc[mask_valid, 'info'].str.extract(RUN_INDEX_SAMPLE_INFO_RE)
        mm.loc[mask_valid, ['site', 'sample_time', 'tank']] = extracted[['site', 'sample_time', 'tank']]
        
        # Title-case and normalize everything to dashes:
        mm['norm'] = mm['sample_time'].str.title().str.replace('_', '-', regex=False)
        mm['sample_time'] = (
            pd.to_datetime(mm['norm'], format='%d-%b-%y', errors='coerce')
            .dt.strftime('%y%m%d')
        )
        
        # For rows that don't have a valid site, set 'tank' to the original 'info'
        mm.loc[~mask_valid, 'tank'] = mm.loc[~mask_valid, 'info']
        mm['tank'] = mm['tank'].apply(normalize_flask_pair_label)
        
        # Label tanks that contain 'zero' in the 'info' column.
        zero_mask = mm['info'].str.contains('zero', case=False, na=False)
        mm.loc[zero_mask, 'tank'] = mm.loc[zero_mask, 'info']
        mm.loc[zero_mask, 'samptype'] = 'zero'
        
        # Label standard tanks where ssvpos is '14'
        mm.loc[mm['ssvpos'] == '14', 'samptype'] = 'std'
        
        # Label tanks matching a specific pattern as 'pfp'
        pfp_mask = mm['tank'].str.match(r'^\d{1,2}-(\d{4}|x{4})$', na=False)
        mm.loc[pfp_mask, 'samptype'] = 'pfp'

        # Process flask runs: split the tank string into flask_id and pair_id.
        flask_mask = mm['samptype'] == 'flask'
        if flask_mask.any():
            tanks = mm.loc[flask_mask, 'tank'].astype(str)

            # extract only if the entire string is digit-digit; else result is NaN
            extracted = tanks.str.extract(r'^(\d+)-(\d+)$')  # columns 0=flask,1=pair

            # fill invalid/missing with '0' and convert to int
            flask_id = extracted[0].fillna('0').astype(int)
            pair_id = extracted[1].fillna('0').astype(int)

            mm.loc[flask_mask, 'flask_id'] = flask_id
            mm.loc[flask_mask, 'pair_id'] = pair_id
    
        # Map run type and compute ccgg event number.
        mm['run_type_num'] = mm['samptype'].str.lower().map(self.run_type_num())
        mm['ccgg_event_num'] = mm.apply(self.fetch_ccgg_event_num, axis=1)
        
        # Estimate and create a run_time column. This is the time the GSPC sequence started.
        mm['time_diff'] = mm['dt_run'].diff()
        mm['segment'] = (mm['time_diff'] > pd.Timedelta(hours=self.RUN_TIME_GAP)).cumsum()
        mm['run_time'] = mm.groupby('segment')['dt_run'].transform('first')
        mm.loc[mm['segment'] == 0, 'run_time'] = pd.NaT  # set the first segment to NaT in case the load only partial data
        
        if save:
            self.save_samplelogs(mm)
            
        return mm
    
    @staticmethod
    def _sample_date(value):
        """Normalize YYMMDD or date-like input to YYYY-MM-DD."""
        if value is None or pd.isna(value):
            return None
        text = str(value).strip()
        if not text or text.lower() in {'nan', 'none', '<na>'}:
            return None
        if re.fullmatch(r'\d{6}', text):
            parsed = pd.to_datetime(text, format='%y%m%d', errors='coerce')
        else:
            parsed = pd.to_datetime(text, errors='coerce')
        return parsed.strftime('%Y-%m-%d') if pd.notna(parsed) else None

    @staticmethod
    def _event_match(row, method):
        """Return a consistent, small event-match record."""
        return {
            'event_num': int(row['num']),
            'event_id': row['id'],
            'sample_date': row['date'],
            'site': row['site'],
            'method': method,
        }

    def resolve_pfp_event(self, row, max_lag_days=None):
        """Resolve one PFP analysis to a CCGG flask event.

        Prefer the explicit site/sample-date metadata.  Numeric PFP package
        IDs also get a bounded fallback to the most recent exact package/flask
        event before analysis.  The fallback is intentionally unavailable for
        ``xxxx`` packages because their package identity is unknown.
        """
        if str(row.get('samptype', '')).lower() != 'pfp':
            return None

        tank_match = PFP_TANK_RE.fullmatch(str(row.get('tank', '')).strip())
        if not tank_match:
            return None

        flask_id = f"{int(tank_match.group('flask')):02d}"
        package = tank_match.group('package')
        site = str(row.get('site', '')).strip()
        sample_date = self._sample_date(row.get('sample_time'))

        # Site codes come from gmd.site rather than a hard-coded two-site map.
        # Require a single match; a wildcard PFP ID can otherwise be ambiguous.
        if re.fullmatch(r'[A-Za-z0-9]{3}', site) and sample_date:
            if package.lower() == 'xxxx':
                event_filter = f"e.id LIKE '%-{flask_id}'"
            else:
                event_filter = f"e.id = '{package}-{flask_id}'"
            sql = f"""
                SELECT e.num, e.id, e.date, s.code AS site
                FROM ccgg.flask_event e
                JOIN gmd.site s ON s.num = e.site_num
                WHERE e.date = '{sample_date}'
                  AND LOWER(s.code) = LOWER('{site}')
                  AND {event_filter}
                ORDER BY e.num;
            """
            exact = self.db.doquery(sql) or []
            if len(exact) == 1:
                return self._event_match(exact[0], 'site_date')
            if len(exact) > 1:
                return None
            if package.lower() != 'xxxx':
                event_id = f"{package}-{flask_id}"
                sql = f"""
                    SELECT e.num, e.id, e.date, s.code AS site
                    FROM ccgg.flask_event e
                    JOIN gmd.site s ON s.num = e.site_num
                    WHERE e.date = '{sample_date}'
                      AND e.id = '{event_id}'
                    ORDER BY e.num;
                """
                same_date_package = self.db.doquery(sql) or []
                sql = f"""
                    SELECT e.num, e.id, e.date, s.code AS site
                    FROM ccgg.flask_event e
                    JOIN gmd.site s ON s.num = e.site_num
                    WHERE e.date = '{sample_date}'
                      AND LOWER(s.code) = LOWER('{site}')
                      AND e.id LIKE '%-{flask_id}'
                    ORDER BY e.num;
                """
                same_site_flask = self.db.doquery(sql) or []
                candidates = {
                    int(row['num']): (row, 'site_date_package')
                    for row in same_date_package
                }
                for row in same_site_flask:
                    candidates[int(row['num'])] = (row, 'site_date_flask')
                if len(candidates) == 1:
                    row, method = next(iter(candidates.values()))
                    return self._event_match(row, method)
                return None

        if package.lower() == 'xxxx':
            return None

        analysis_time = pd.to_datetime(row.get('dt_run'), errors='coerce')
        if pd.isna(analysis_time):
            return None
        analysis_date = analysis_time.strftime('%Y-%m-%d')
        lag_days = int(
            self.PFP_EVENT_MAX_LAG_DAYS
            if max_lag_days is None else max_lag_days
        )
        if lag_days < 1:
            raise ValueError('max_lag_days must be at least 1')
        event_id = f"{package}-{flask_id}"
        sql = f"""
            SELECT e.num, e.id, e.date, s.code AS site
            FROM ccgg.flask_event e
            JOIN gmd.site s ON s.num = e.site_num
            WHERE e.id = '{event_id}'
              AND e.date <= '{analysis_date}'
              AND e.date >= DATE_SUB('{analysis_date}', INTERVAL {lag_days} DAY)
            ORDER BY e.date DESC, e.num DESC
            LIMIT 2;
        """
        recent = self.db.doquery(sql) or []
        if not recent:
            return None
        if len(recent) > 1 and recent[0]['date'] == recent[1]['date']:
            return None
        return self._event_match(recent[0], 'recent_package')

    def resolve_ccgg_flask_event(self, row):
        """Resolve a CCGG flask run as a flask (not a PFP) to its CCGG event.

        For flask rows with no HATS pair whose label gives a site, sample date
        and a CCGG flask id, e.g. GRF firn air 'grf_12_may_26_#C14#11'. Needs
        one ccgg.flask_event with that id and site on the sample date, or,
        failing that, exactly one within a day of it (a local vs UTC date).
        """
        if str(row.get('samptype', '')).lower() != 'flask':
            return None
        pair_id = pd.to_numeric(row.get('pair_id'), errors='coerce')
        if pd.notna(pair_id) and pair_id > 0:
            return None
        flask_id = str(row.get('tank', '') or '').strip()
        if (not flask_id or flask_id.lower() in {'nan', 'none'}
                or FLASK_PAIR_LABEL_RE.fullmatch(flask_id)
                or not CCGG_FLASK_ID_RE.fullmatch(flask_id)):
            return None
        site = str(row.get('site', '') or '').strip()
        sample_date = self._sample_date(row.get('sample_time'))
        if not re.fullmatch(r'[A-Za-z0-9]{3}', site) or not sample_date:
            return None

        sql = """
            SELECT e.num, e.id, e.date, s.code AS site
            FROM ccgg.flask_event e
            JOIN gmd.site s ON s.num = e.site_num
            WHERE e.id = %s
              AND LOWER(s.code) = LOWER(%s)
              AND e.date BETWEEN DATE_SUB(%s, INTERVAL 1 DAY) AND DATE_ADD(%s, INTERVAL 1 DAY)
            ORDER BY e.num;
        """
        rows = self.db.doquery(sql, (flask_id, site, sample_date, sample_date)) or []
        exact = [r for r in rows if str(r['date']) == sample_date]
        if len(exact) == 1:
            return self._event_match(exact[0], 'flask_site_date')
        if not exact and len(rows) == 1:
            return self._event_match(rows[0], 'flask_site_near_date')
        print(f"Warning: M4 flask {site} {sample_date} #{flask_id}: "
              f"{len(exact) or len(rows)} CCGG events match; ccgg_event_num left empty")
        return None

    def fetch_ccgg_event_num(self, row):
        """Determine and return the CCGG event number for one PFP flask, or
        for one CCGG flask run as a flask."""
        try:
            if str(row.get('samptype', '')).lower() == 'pfp':
                match = self.resolve_pfp_event(row)
            else:
                match = self.resolve_ccgg_flask_event(row)
            return match['event_num'] if match else None
        except Exception as exc:
            print(f"Error resolving CCGG event for {row.get('tank')}: {exc}")
            return None
    
    def save_samplelogs(self, merged_df):
        # Define the output directory (assuming it's a directory)
        log_dir = self.gc_dir / 'logs' / 'sample.log'
        
        # Select the desired columns from your DataFrame.
        df_out = merged_df[['dt_sync', 'date', 'time', 'ssvpos', 'samptype', 'site', 'sample_time', 'tank', 'net_pressure']].copy()

        # Rename the columns to match the desired header.
        df_out.columns = ['dt_sync', 'date', 'time', 'port', 'type', 'site', 'sample_time', 'tank', 'psamp']

        # Replace missing values with '-' in selected string-based columns
        df_out[['port', 'type', 'site', 'sample_time', 'tank', 'psamp']] = (
            df_out[['port', 'type', 'site', 'sample_time', 'tank', 'psamp']].fillna('-')
        )
        # Extract the year into a new column.
        df_out['year'] = df_out['dt_sync'].dt.year
        
        # Process each group by year.
        for year, group in df_out.groupby('year'):
            # Create the file name: take the last two digits of the year and append "01"
            file_name = f"{str(year)[2:]}01"
            file_path = log_dir / file_name
            
            # Prepare the new data: drop columns that aren't needed in the output.
            new_data = group.drop(columns=['dt_sync', 'year'])
            
            # Ensure the new data is all string for consistency when merging.
            new_data = new_data.astype(str)
            
            if file_path.exists():
                # Load the existing data (assuming tab-separated values).
                existing_data = pd.read_csv(file_path, sep='\t', dtype=str)
                # Concatenate the existing data with the new data.
                merged_data = pd.concat([existing_data, new_data], ignore_index=True)
                # Drop duplicate rows and sort the merged data.
                # Here, we sort by date, time, and port columns; adjust as necessary.
                merged_data = merged_data.drop_duplicates(subset=['date', 'time']).sort_values(by=['date', 'time'])
                print(f'Updating existing file: {file_path} total rows = {merged_data.shape[0]}')
                merged_data.to_csv(file_path, sep='\t', index=False)
            else:
                print(f'Creating new file: {file_path}')
                # Save the new data as-is if no file exists.
                new_data.to_csv(file_path, sep='\t', index=False)
                
    def ng_analysis(self, df):
        """ Inserts and updates data in the hats.ng_analysis table. 
            These routines work on the whole df. Make sure df is trimmed to the pertinent data. """
        self.insert_ng_analysis(df)
        self.update_pfp_flask_port(df)
        self.link_hatsflask_events(df['dt_run'].min(), df['dt_run'].max())
        self.tag_test_flask_runs(df['dt_run'].min(), df['dt_run'].max())
        df = self.return_analysis_nums(df)
        return df

    def tag_test_flask_runs(self, start_time, end_time=None):
        """ Set test_num on equipment test flasks run as ordinary flasks: rows with
        test_num 0 whose hatsflask event is a test's (ccgg_equip.equip_tests_view).
        Run after link_hatsflask_events. Sample and run types are unchanged, and a
        reimport keeps the tag (insert_ng_analysis keeps test_num on unchanged,
        unprefixed labels). start_time None = all rows (the one-time backfill).
        Returns the number of rows tagged.
        """
        params = [self.inst_num]
        where = ''
        if start_time is not None:
            if pd.isna(start_time):
                return 0
            where += ' AND a.analysis_time >= %s'
            params.append(pd.Timestamp(start_time).strftime('%Y-%m-%d %H:%M:%S'))
        if end_time is not None:
            where += ' AND a.analysis_time <= %s'
            params.append(pd.Timestamp(end_time).strftime('%Y-%m-%d %H:%M:%S'))
        todo = self.db.doquery(f"""
            SELECT e.test_num, COUNT(*) AS n
              FROM hats.ng_analysis a
              JOIN (SELECT DISTINCT test_num, hatsflask_event_num FROM ccgg_equip.equip_tests_view
                     WHERE test_num > 0 AND hatsflask_event_num IS NOT NULL) e
                ON e.hatsflask_event_num = a.hatsflask_event_num
             WHERE a.inst_num = %s AND a.test_num = 0 {where}
             GROUP BY e.test_num""", params) or []
        if not todo:
            return 0
        self.db.doquery(f"""
            UPDATE hats.ng_analysis a
              JOIN (SELECT DISTINCT test_num, hatsflask_event_num FROM ccgg_equip.equip_tests_view
                     WHERE test_num > 0 AND hatsflask_event_num IS NOT NULL) e
                ON e.hatsflask_event_num = a.hatsflask_event_num
               SET a.test_num = e.test_num
             WHERE a.inst_num = %s AND a.test_num = 0 {where}""", params)
        for r in todo:
            print(f"Test {r['test_num']}: {r['n']} test flask analyses run as flasks, test_num set")
        return sum(int(r['n']) for r in todo)

    def insert_ng_analysis(self, df):
        """
        Inserts or updates rows in hats.ng_analysis using a batch insert.
        This function uses db.doMultiInsert to perform the insertions.
        """
        df = df.copy()
        df['test_num'] = df['tank'].apply(parse_test_num)
        candidates = sorted(set(df.loc[df['test_num'] > 0, 'test_num']))
        if candidates:
            placeholders = ','.join(['%s'] * len(candidates))
            rows = self.db.doquery(
                'SELECT DISTINCT test_num FROM ccgg_equip.equip_tests_view '
                f'WHERE test_num IN ({placeholders})', tuple(candidates)
            )
            valid = {int(row['test_num']) for row in rows or []}
            for test_num in candidates:
                if test_num not in valid:
                    print(f'Warning: M4 test {test_num} is not in '
                          'ccgg_equip.equip_tests_view; storing test_num=0')
            df.loc[~df['test_num'].isin(valid), 'test_num'] = 0
        df.loc[df['test_num'] > 0, 'run_type_num'] = 10

        sql_insert = """
        INSERT INTO hats.ng_analysis (
            analysis_time,
            run_time,
            inst_num,
            run_type_num,
            port,
            port_info,
            pair_id_num,
            flask_id, 
            ccgg_event_num,
            test_num
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        ON DUPLICATE KEY UPDATE
            -- Compare original identity before replacing port_info/run_type_num.
            tank_serial_num = IF(port_info <=> VALUES(port_info)
                                 AND run_type_num = VALUES(run_type_num),
                                 tank_serial_num, NULL),
            test_num     = IF(VALUES(test_num) = 0
                              AND port_info = VALUES(port_info)
                              AND TRIM(port_info) NOT REGEXP '^[Tt][0-9]{4}([_ -]|$)',
                              test_num, VALUES(test_num)),
            run_type_num = VALUES(run_type_num),
            run_time     = VALUES(run_time),
            port         = VALUES(port),
            port_info    = VALUES(port_info),
            pair_id_num  = VALUES(pair_id_num),
            flask_id     = VALUES(flask_id),
            ccgg_event_num = VALUES(ccgg_event_num)
        """

        df = df.fillna('')
        params = []

        for _, row in df.iterrows():
            # Skip rows where run_time is NaT (this is the first run in the loaded dataframe and maybe a partial run)
            if row.run_time is not pd.NaT:
                p = (
                    row.dt_run,
                    row.run_time,
                    self.inst_num,
                    row.run_type_num,
                    row.ssvpos,
                    row.tank,
                    row.pair_id,
                    row.flask_id,
                    row.ccgg_event_num,
                    int(row.test_num),
                )
                params.append(p)
    
                if self.db.doMultiInsert(sql_insert, params): 
                    params=[]

        # Process any remaining rows in the final batch:
        self.db.doMultiInsert(sql_insert, params, all=True)
        
    def update_pfp_flask_port(self, df):
        """ Specifically looks at PFP runs and uses the port_info column. This column has
            flask port followed by pfp id. 
            Reads the flask port from port_info and updates the flask_port column for PFPs only. 
            run_type_num = 5 are all PFP runs. """
            
        start_time = df['dt_run'].min()
        sql = f"""
            UPDATE hats.ng_analysis
            SET flask_port = CAST(SUBSTRING_INDEX(port_info, '-', 1) AS UNSIGNED)
            WHERE inst_num = {self.inst_num}
                AND run_type_num = 5
                AND analysis_time > '{start_time}';
        """
        self.db.doquery(sql)

    def insert_ancillary_data(self, df):
        """
        Inserts or updates rows in hats.ng_analysis using a batch upsert.
        This function uses db.doMultiInsert to perform the insertions.
        """
        sql_insert = """
            INSERT INTO hats.ng_ancillary_data (
                analysis_num,
                init_p,
                final_p,
                net_pressure,
                initp_rsd,
                finalp_rsd,
                low_flow,
                cryocount,
                loflocount,
                last_flow,
                last_vflow,
                pfpopen,
                pfpclose,
                pfp_press1,
                pfp_press2,
                pfp_press3,
                trap_cold,
                trap_hot
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
            )
            ON DUPLICATE KEY UPDATE
                init_p       = VALUES(init_p),
                final_p      = VALUES(final_p),
                net_pressure = VALUES(net_pressure),
                initp_rsd    = VALUES(initp_rsd),
                finalp_rsd   = VALUES(finalp_rsd),
                low_flow     = VALUES(low_flow),
                cryocount    = VALUES(cryocount),
                loflocount   = VALUES(loflocount),
                last_flow    = VALUES(last_flow),
                last_vflow   = VALUES(last_vflow),
                pfpopen      = VALUES(pfpopen),
                pfpclose     = VALUES(pfpclose),
                pfp_press1   = VALUES(pfp_press1),
                pfp_press2   = VALUES(pfp_press2),
                pfp_press3   = VALUES(pfp_press3),
                trap_cold    = VALUES(trap_cold),
                trap_hot     = VALUES(trap_hot)
            """

        # trap temps are DOUBLE columns: keep NaN as NULL rather than ''
        traps = df[['trap_cold', 'trap_hot']].astype(object).where(df[['trap_cold', 'trap_hot']].notna(), None)
        df = df.fillna('')
        params = []

        for pos, (idx, row) in enumerate(df.iterrows()):
            p = (
                row.analysis_num,
                row.init_p,
                row.final_p,
                row.net_pressure,
                row.initp_rsd,
                row.finalp_rsd,
                row.low_flow,
                row.cryocount,
                row.loflocount,
                row.last_flow,
                row.last_vflow,
                row.pfpopen,
                row.pfpclose,
                row.pfp_press1,
                row.pfp_press2,
                row.pfp_press3,
                traps.iat[pos, 0],
                traps.iat[pos, 1],
            )
            params.append(p)

            if self.db.doMultiInsert(sql_insert, params): 
                params=[]

        # Process any remaining rows in the final batch:
        self.db.doMultiInsert(sql_insert, params, all=True)

class M4_Serial_Numbers(M4_Instrument):

    SX_RE  = re.compile(r"(?i)\b(?:e)?sx[\s_-]*([0-9]{3,})(?![0-9])")  # esx-3531 / sx_3531 / sx 3531
    DIG_RE = re.compile(r"([0-9]{4,})")
    # A whole label token that could be a full tank serial (letters and digits,
    # e.g. DT0049855, AAL-072123); test labels are matched on these exactly.
    SERIAL_TOKEN_RE = re.compile(r"^(?=.*[A-Za-z])(?=.*[0-9])[A-Za-z0-9-]{5,}$")
    TEST_RUN_TYPE = 10

    def __init__(self):
        super().__init__()
        self._fill_serial_cache = {}
    
    def find_missing_serials(self, refresh_date=None):
        """Find unresolved serials, optionally rechecking runs starting on a date.

        Filter refreshes by run_time so overnight injections stay with their
        sequence. The default retains the existing missing-only lookup.
        """
        serial_filter = "tank_serial_num is NULL"
        params = None
        if refresh_date is not None:
            refresh_date = date.fromisoformat(str(refresh_date))
            serial_filter = (
                "(tank_serial_num is NULL OR (run_time >= %s AND run_time < %s))"
            )
            params = (refresh_date, refresh_date + timedelta(days=1))
        sql = f"""
            SELECT * FROM hats.ng_analysis
            where inst_num = {self.inst_num}
            and {serial_filter}
            and pair_id_num = 0
            and port NOT in (1, 2, 12)   -- zero air and PFP ports; port 14 (standard) gets its serial too
            and port_info not like "%zero%"
            and port_info not like "%junk%"
            and port_info != ''
            and run_time > '{pd.to_datetime(self.start_date, format="%Y%m%d").date()}'
            order by analysis_time;
        """
        if params:
            # MySQLdb formats bound parameters with %, so escape LIKE wildcards.
            sql = sql.replace('%zero%', '%%zero%%').replace('%junk%', '%%junk%%')
        rows = self.db.doquery(sql, params) if params else self.db.doquery(sql)
        return pd.DataFrame(rows)

    def update_serials(self, refresh_date=None):
        """Resolve missing serials and repair mismatches in an explicit refresh."""
        df = self.find_missing_serials(refresh_date)
        if df.empty:
            return
        df = self.add_fill_serial_matches(df)
        # Preserve manual identities when the label cannot be resolved, and
        # avoid rewriting rows whose canonical serial is already correct.
        changed = df['fill_serial_match'].notna() & (
            df['tank_serial_num'].fillna('') != df['fill_serial_match']
        )
        df.loc[changed].apply(self.insert_fill_serial, axis=1)

    def port_key(self, port_info):
        """
        Returns:
        - 'sx-####' if an sx/esx tag is present
        - otherwise the first digit run after removing any T####_ prefix
        - otherwise None
        """
        if port_info is None or (isinstance(port_info, float) and pd.isna(port_info)):
            return None

        s = str(port_info).strip().lower()
        s = TEST_LABEL_RE.sub('', s, count=1)

        m = self.SX_RE.search(s)
        if m:
            return f"sx-{m.group(1)}"

        m = self.DIG_RE.search(s)
        if m:
            return m.group(1)
        return None

    def lookup_fill_serial(self, port_key):
        """Substring match of a port key in reftank.fill; None unless exactly one serial.

        Results (and the ambiguity warning) are cached per key, so a tank
        run on several injections is looked up and reported once.
        """
        if port_key is None or (isinstance(port_key, float) and pd.isna(port_key)):
            return None
        port_key = str(port_key)
        if port_key in self._fill_serial_cache:
            return self._fill_serial_cache[port_key]

        key = port_key.replace("'", "''")
        sql = f"SELECT serial_number FROM reftank.fill WHERE serial_number LIKE '%{key}%';"
        rows = self.db.doquery(sql) or []
        serials = [r.get('serial_number') for r in rows if r.get('serial_number')]
        unique_serials = list(dict.fromkeys(serials))
        result = None
        if len(unique_serials) > 1:
            print(f"Warning: multiple distinct serial_number matches for port_key {port_key}: {unique_serials}")
        elif unique_serials:
            result = unique_serials[0]
        self._fill_serial_cache[port_key] = result
        return result

    def test_label_serial(self, port_info):
        """Tank serial named in a Test run label, or None.

        Test run (run_type_num 10) labels are per-injection sample ids, mostly
        flask numbers (t1093_7187 is HATS flask 7187), so the substring match
        used for tank labels would turn a flask number into some unrelated tank
        serial. Here only an explicit sx tag (t1080_sx-3574) or a whole token
        that is exactly a reftank.fill serial (t1062_DT0049855_w_reg) counts.
        """
        if port_info is None or (isinstance(port_info, float) and pd.isna(port_info)):
            return None
        s = TEST_LABEL_RE.sub('', str(port_info).strip(), count=1)

        m = self.SX_RE.search(s)
        if m:
            return self.lookup_fill_serial(f"sx-{m.group(1)}")

        tokens = [t for t in re.split(r"[\s_#]+", s) if self.SERIAL_TOKEN_RE.match(t)]
        if not tokens:
            return None
        cache_key = ('exact',) + tuple(t.upper() for t in tokens)
        if cache_key in self._fill_serial_cache:
            return self._fill_serial_cache[cache_key]

        in_list = ", ".join("'" + t.replace("'", "''") + "'" for t in tokens)
        rows = self.db.doquery(
            f"SELECT DISTINCT serial_number FROM reftank.fill WHERE serial_number IN ({in_list});"
        ) or []
        serials = [r['serial_number'] for r in rows if r.get('serial_number')]
        result = serials[0] if len(serials) == 1 else None
        if len(serials) > 1:
            print(f"Warning: test label {port_info!r} names several tank serials: {serials}")
        self._fill_serial_cache[cache_key] = result
        return result
    
    def insert_fill_serial(self, row):
        serial = row.get('fill_serial_match')
        if serial is None or (isinstance(serial, float) and pd.isna(serial)):
            return "skipped: no fill_serial_match"

        serial_sql = str(serial).replace("'", "''")

        if 'num' in row and pd.notna(row['num']):
            where_clause = f"num = {int(row['num'])} AND inst_num = {self.inst_num}"
        else:
            a_time = str(row.get('analysis_time'))[:19]
            if not a_time or a_time.lower() == 'nan':
                return "skipped: no key for update"
            where_clause = f"analysis_time = '{a_time}' AND inst_num = {self.inst_num}"

        sql = f"""UPDATE hats.ng_analysis
                  SET tank_serial_num = '{serial_sql}'
                  WHERE {where_clause};"""
        self.db.doquery(sql)
        return f"updated {where_clause} -> {serial}"
    
    def add_fill_serial_matches(self, df):
        df = df.copy()
        if 'port_key' not in df.columns:
            df['port_key'] = df['port_info'].apply(self.port_key)
        flask_pair_mask = df['port_info'].apply(is_flask_pair_label)
        df.loc[flask_pair_mask, 'port_key'] = None
        if 'run_type_num' in df.columns:
            test_mask = pd.to_numeric(df['run_type_num'], errors='coerce').eq(self.TEST_RUN_TYPE)
        else:
            test_mask = pd.Series(False, index=df.index)
        df.loc[test_mask, 'port_key'] = None
        df['fill_serial_match'] = df['port_key'].apply(self.lookup_fill_serial)
        df.loc[test_mask, 'fill_serial_match'] = df.loc[test_mask, 'port_info'].apply(self.test_label_serial)
        return df


if __name__ == '__main__':

    opt = argparse.ArgumentParser(
        description="""Load GSPC pressure files (.xl) from chemstation directory. Merge these data
        with imported chromatogram names (.run_index) and save to sample.log files. """
    )
    opt.add_argument("-d", dest="duration", default='2ME',
                    help="Select the most recent portion of data to process (duration such as 2W, 1ME, 2ME, 1Y, etc., default=2ME)")  
    opt.add_argument("--all", action='store_true',
                    help="Instead of using duration, insert/update all M4 data.")
    opt.add_argument("-i", "--insert", action='store_true',
                    help="Insert data into HATS DB tables (ng_analysis, etc.)")
    opt.add_argument("--refresh-serials", type=date.fromisoformat, metavar="YYYY-MM-DD",
                    help="Recheck existing tank serials for runs starting on this date (requires -i)")
    opt.add_argument("--tag-test-flasks", action='store_true',
                    help="Set test_num on every M4 analysis of an equipment test flask run as an "
                         "ordinary flask (by its hatsflask event), then exit")
    
    options = opt.parse_args()
    if options.refresh_serials and not options.insert:
        opt.error("--refresh-serials requires -i/--insert")
    
    m4 = M4_SampleLogs()
    if options.tag_test_flasks:
        n = m4.tag_test_flask_runs(None)
        print(f'test_num set on {n} M4 analyses.')
        raise SystemExit(0)
    sn = M4_Serial_Numbers()
    
    if options.all:
        df = m4.merged_rundata(duration='all')
    else:
        df = m4.merged_rundata(duration=options.duration)
        
    if options.insert:
        pd.set_option('future.no_silent_downcasting', True)
        df = m4.ng_analysis(df)
        m4.insert_ancillary_data(df)
        sn.update_serials(options.refresh_serials)
            
        print(f'Inserted or updated {df.shape[0]} rows in hats.ng_analysis and ng_ancillary_data.')
    else:
        # Just surface missing-serial warnings without updating DB
        print( "Finding missing serial numbers (no DB updates)...")
        sn_df = sn.find_missing_serials()
        if not sn_df.empty:
            sn_df = sn.add_fill_serial_matches(sn_df)
            sn_df = sn_df.dropna(subset=['port_key'])
            unique_sn_df = sn_df.drop_duplicates(subset='port_key')
            print(unique_sn_df[['analysis_time', 'port_info', 'port_key', 'fill_serial_match']])
    
