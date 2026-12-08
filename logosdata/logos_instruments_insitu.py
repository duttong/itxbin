"""In-situ GC instrument classes: IE3, CATS (per-site), and BLD1.
Import public names through the logos_instruments facade."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
from pathlib import Path
from datetime import datetime, timedelta, timezone
import time

from logos_instruments_core import HATS_DB_Functions, Normalizing

class IE3_Instrument(HATS_DB_Functions):
    """Class for accessing IE3 specific functions in the HATS database.
       Currently only one deployed at SMO, but code is structured to support multiple sites if needed in the future.
    """

    RUN_TYPE_MAP = {
        "All": None,
        "Air Samples": "air",
        "Calibrations": "cal",
    }
    DEFAULT_ANALYTE_NAME = "N2O (a)"
    DEFAULT_ANALYTE_CHANNEL = "a"
    STANDARD_PORT_NUM = 5
    CAL1_PORT = 9
    CAL2_PORT = 1
    AIR_PORTS = [3, 7]
    EXCLUDE = [1, 2, 5, 9]  # tank and stop ports; autoscale samples uses only air ports 3 & 7
    AUTOSCALE_STANDARD_PORTS = [1, 5, 9]  # ref tank + high/low standards

    # Explicit (serial, fill_code, pnum) -> source pnum overrides for tanks
    # with no independent scale_assignments row on the requested parameter.
    # CC487772/A and CC479994/A were BRW CAL2/CAL1 tanks only ever measured
    # for CFC-11 on M3 (mass-spec scale CFC11_B, pnum 29); no instrument has
    # measured either on the GC/ECD-family CFC11 scale (pnum 114) that
    # IE3/CATS/FE3/BLD1 use, and the two scales have never overlapped on any
    # tank in this database (no empirical conversion factor exists), so this
    # borrows the M3 value as-is rather than leaving CATS with no assignment
    # at all. This mirrors the operator's own field-note intent for
    # CC479994 (~stand/CC479994: "use MSD [M3/M4] for F11, F12, F113, CCl4,
    # MC, H1211") -- only CFC-11 needs an explicit override here because it's
    # the sole gas in that list split across two parameter_nums (114 vs 29);
    # CFC12/CFC113/CCl4/CH3CCl3/H1211 share one pnum between M-series and
    # FE3/CATS, so scale_assignment_history() already reads the M3-written
    # row directly with no override needed. Scoped to these tank/fill/pnum
    # entries deliberately -- do not widen to a blanket 114->29 fallback;
    # add another explicit entry here if the same gap recurs for another
    # tank/fill. The MLO and SMO cal tank/fills below are the same case: no
    # stdgc/FE3 CFC-11 (pnum 114) measurement on that fill, only m3 (pnum 29).
    SCALE_ASSIGNMENT_SOURCE_OVERRIDES = {
        ('CC487772', 'A', 114): 29,
        ('CC479994', 'A', 114): 29,
        ('CC487791', 'A', 114): 29,    # MLO cal1 2020-2022
        ('ALMX067992', 'A', 114): 29,  # MLO cal2 2005-2007
        ('AAL073347', 'B', 114): 29,   # MLO cal2 2019-2022
        ('DT0024636', 'A', 114): 29,   # SMO cal1 2020-2022
        ('CC479743', 'A', 114): 29,    # SMO cal2 2020-2022
    }

    # Temporary splits of a fill for tanks refilled without a reftank.fill
    # record. caldrift then assigns the whole fill from post-refill
    # calibrations, which is wrong for the period the tank was actually on
    # an instrument. Each entry is (serial, fill_code, pnum) -> (split_date,
    # coef0, unc_c0, search_window): before split_date the fill takes the
    # given pre-refill value, after it keeps the caldrift value. An entry
    # goes dead once any fill starts inside search_window (the gap between
    # the last pre-refill and first post-refill calibration), so it can stay
    # in place until the real fill record is added and caldrift rerun.
    # ALM067679 (MLO cal2 2000-09-08..2001-06-25) was refilled between the
    # 2002-01-08 m3 and 2002-07-30 stdgc calibrations: SF6 4.69 -> 5.10,
    # N2O 315.5 -> 317.5, CH3CCl3 43.9 -> 30.9, HCFC-22 145 -> 167. caldrift
    # fill A blends both contents (SF6 5.101, CH3CCl3 31.4), which put MLO
    # SF6 ~0.5 ppt high and CH3CCl3 ~30% off in 2000-09..2001-06. The
    # values below are the means of the pre-refill stdgc/m3 calibrations
    # (unc = their standard error). An optional 5th/6th element sets the
    # post-refill coef0/unc_c0 instead of keeping caldrift's blended value.
    # ALM-066023 fill B (3 contents, refills 2004..2008 and 2012..2014)
    # and AAL070045 fill A (refill 2005-03..05): CH3CCl3 only so far, for
    # SMO, which used ALM-066023 in 2002-03 (30.41) and AAL070045 in
    # 2005-06 (17.27).
    UNRECORDED_FILL_SPLITS = {
        ('ALM067679', 'A', 6): ('2002-01-09', 4.6925, 0.031, ('2001-12-18', '2002-07-30')),
        ('ALM067679', 'A', 5): ('2002-01-09', 315.48, 0.41, ('2001-12-18', '2002-07-30')),
        ('ALM067679', 'A', 131): ('2002-01-09', 43.899, 0.126, ('2001-12-18', '2002-07-30')),
        ('ALM067679', 'A', 34): ('2002-01-09', 8.033, 0.339, ('2001-12-18', '2002-07-30')),
        ('ALM067679', 'A', 26): ('2002-01-09', 4.2012, 0.016, ('2001-12-18', '2002-07-30')),
        ('ALM067679', 'A', 22): ('2002-01-09', 540.933, 0.940, ('2001-12-18', '2002-07-30')),
        ('ALM067679', 'A', 37): ('2002-01-09', 99.0005, 0.177, ('2001-12-18', '2002-07-30')),
        ('ALM067679', 'A', 114): ('2002-01-09', 259.06, 0.33, ('2001-12-18', '2002-07-30')),
        ('ALM067679', 'A', 32): ('2002-01-09', 82.427, 0.516, ('2001-12-18', '2002-07-30')),
        ('ALM-066023', 'B', 131): ('2004-01-06', 30.411, 0.117, ('2004-01-06', '2008-04-09')),
        ('AAL070045', 'A', 131): ('2005-03-26', 25.723, 0.130, ('2005-03-26', '2005-05-02'),
                                  17.275, 0.061),
    }

    # Multiplicative corrections to a fill's assignment, applied in
    # processing only (hats.scale_assignments is left as is; its comment
    # notes the factor). For fills whose only calibrations are on an
    # instrument known to read off for that gas, where no M-series value
    # exists. (serial, fill_code, pnum) -> (factor, reason); scales coef0,
    # unc_c0 and any approved drift terms.
    # AAL072101 A and AAL072269 A (SUM cal1/cal2 2012-08..2015-05) have only
    # STDGC H1211 values. STDGC read ~3% high vs M3 on AAL072101's earlier
    # fills, and SUM's tank-change height ratios and M* both put the two
    # fills ~3% high: SUM H1211 read +0.147 ppt vs M* with them, +0.027
    # with x0.97 (2026-10-25).
    # ALM-052780 A (SPO cal2 1998-04-08..1999-07-02) has one N2O value,
    # stdgc 311.6 (sd 1.02, 2002-09-12, three years after SPO). Against
    # OTTO/CCGG flasks at SPO the tank would need 312.6-312.9 in every
    # month the instrument was healthy (Apr-Aug 1998, May-Jun 1999); its
    # neighbours ALM-038416 and ALM-064981 agree with the flasks to
    # +-0.5 ppb. x1.0037 -> 312.75 (2026-11-14). Sep 1998 - 1999-05-07 is
    # a detector-response drift no tank value fixes (tag 328 there).
    # The same fill's CH3CCl3 is the 2002 stdgc 81.58 (sd 1.62); m3 read 89.117
    # on 1996-11-06, and the tank lost CH3CCl3 in between. SPO CATS with 81.58
    # read 11-13% below the M1/OTTO flasks for 1998-04..1999-07; the neighbouring
    # cal2 tanks read 1.3-2.9% low. x1.0924 (= 89.117/81.58, the m3 value) leaves
    # it 2.6-5% low; matching the flasks would need x1.133, above the tank's own
    # 1996 calibration (2026-11-14).
    # ALM-052750 B CHCl3 (SPO cal1 1999-01-25..2000-02-16): m3 read 8.64 on 1998-08-15
    # and 11.85 on 2000-06-05, after it left SPO; the assignment is the fit mean, 10.95.
    # On SPO cal1 with 10.95, CATS read 25% below the M1 flasks; with 8.64 it is within
    # ~5%. x0.789 -> 8.64 (2026-11-14; cats_qc/spo_processing/spo_chcl3_review.md).
    # CC456911 D CFC113 (SPO cal2 2019-09-11..2021-02-03): stdgc 72.18 on 2018-10-05, m3 70.14 on
    # 2018-10-11 (FE3 68.3-68.7 in 2023). With 72.18, SPO CATS reads ~M3 x1.048 in that period and
    # steps -2.1% when the tank leaves; with the m3 value it reads ~M3 x1.018 (CATS target x1.021).
    # x0.9717 -> 70.14 (2026-11-14). Replaces part of the 2026-09-27 offsets #121/#122.
    SCALE_ASSIGNMENT_FACTORS = {
        ('ALM-052780', 'A', 5): (1.0037, 'single noisy stdgc N2O cal; SPO flasks put it ~1.2 ppb higher'),
        ('ALM-052780', 'A', 131): (1.0924, 'CH3CCl3 lost in the tank: 2002 stdgc 81.58 -> 1996 m3 89.117'),
        ('ALM-052750', 'B', 34): (0.789, 'CHCl3 grew in the tank: fit mean 10.95 -> 1998-08 m3 8.64 (SPO cal1 1999)'),
        ('CC456911', 'D', 32): (0.9717, 'CFC113 stdgc 72.18 vs m3 70.14 a week later; SPO cal2 2019-09..2021-02 steps 2.1% at its removal'),
        ('AAL072101', 'A', 26): (0.97, 'STDGC H1211 ~3% high (SUM 2012-14, STDGC/M3 on earlier fills)'),
        ('AAL072269', 'A', 26): (0.97, 'STDGC H1211 ~3% high (SUM 2012-14 tank-change ratios, M*)'),
        # SUM CHCl3 cal2 STDGC -> m3 ties (ALM067726 C 1.019, AAL072111 A 1.021, AAL072269 A 1.058,
        # AAL072099 B 1.058) are in hats.scale_assignments itself (coef0, unc_c0, comment;
        # sql/sum_chcl3_scale_assignment_m3_ties_261116.sql), not here: do not add them again.
    }

    # Tank drift. caldrift stores value(t) = coef0 + coef1*x + coef2*x**2,
    # x = decimal year - tzero. IE3/CATS apply the drift terms only where
    # the fit is trustworthy for how this instrument used the tank: at
    # least DRIFT_MIN_N calibrations, and the drift may change the value by
    # no more than DRIFT_MAX_PCT over the time the tank was on this
    # instrument's ports. Other fills keep coef0 (the value at tzero), as
    # before. Two-point fits through a refill or through reactive loss
    # (e.g. AAL070764 CCl4 fill C) fail the gate. DRIFT_EXCLUDE turns drift
    # off for named (serial, fill_code, pnum) fills that pass the gate but
    # are known to be wrong (pnum None = every gas in that fill);
    # DRIFT_INCLUDE lets named fills with n < DRIFT_MIN_N through. Decisions
    # are kept in self.drift_decisions.
    APPLY_SCALE_DRIFT = True
    DRIFT_MIN_N = 3
    DRIFT_MAX_PCT = 5.0
    # Fills with a probable unrecorded refill, found by
    # cats_qc/tank_refill_check.py (two or more of SF6, N2O, HCFC-22,
    # HFC-134a and CFC-12 jump between calibrations of one fill code).
    # caldrift fits one line through both contents, so its coef1 describes
    # the refill, not drift. Remove an entry once its fill record is added
    # and caldrift rerun.
    DRIFT_EXCLUDE = {
        ('AAL070045', 'A', None), ('AAL070048', 'A', None), ('AAL070056', 'C', None),
        ('AAL071165', 'C', None), ('AAL072334', 'A', None), ('ALM-032489', 'C', None),
        ('ALM-066023', 'B', None), ('ALM067679', 'A', None), ('ALM067683', 'A', None),
        ('CC416397', 'A', None), ('CC456880', 'A', None), ('CC456884', 'A', None),
        ('CC456917', 'A', None),
    }
    # Fills whose drift is applied although they have fewer than
    # DRIFT_MIN_N calibrations; DRIFT_MAX_PCT and DRIFT_EXCLUDE still apply.
    # Keyed on (serial, fill_code, pnum): each fill code is a separate air
    # fill in that cylinder, so an entry never carries over to another fill
    # or gas. Add a fill only when calibrations bracket its time on the
    # instrument and an independent instrument shows the same drift.
    # AAL070409 A CCl4 (NWR Cal 1 2005-02..2008-07): caldrift's two STDGC
    # points (86.64 2005-01, 84.51 2008-07) give -0.61 ppt/yr; M3 shows the
    # same loss (85.98 2005-02, 82.68 2008-09). Without it, NWR cal1 stepped
    # -1.4 ppt at the 2005-02-18 install (2026-11-09).
    DRIFT_INCLUDE = {
        ('AAL070409', 'A', 37),
    }

    # IE3 ran pre-production test data before 2026; hide it from the GUI run
    # list and timeseries. CATS (subclass) overrides this to None to keep its
    # full record. load_data is intentionally not floored so batch/programmatic
    # callers can still reach any date.
    DATA_START_DATE = '2026-01-01'

    # mf_method_num values in hats.ng_insitu_mole_fractions; the calibration
    # method is recorded per-week per-analyte on the air rows themselves.
    MF_METHOD_REF = 1            # mf = normalized_resp * coef0(ref tank); no weekly fit
    MF_METHOD_SCALE_SIMPLE = 1   # alias for MF_METHOD_REF (scale-simple to ref tank)
    MF_METHOD_CAL12 = 2          # 2-point weekly fit through both cal tanks
    MF_METHOD_CAL1 = 3           # single tank through origin, CAL1_PORT (9)
    MF_METHOD_CAL2 = 4           # single tank through origin, CAL2_PORT (1)
    MF_METHOD_LABELS = {1: 'ref', 2: 'cal12', 3: 'cal1', 4: 'cal2'}
    # methods 2/3/4 build a weekly ng_response fit; method 1 (ref) does not.
    NG_RESPONSE_METHODS = (2, 3, 4)

    def __init__(self, site: str = "smo"):
        super().__init__('ie3')
        site = site.lower()
        valid_sites_dict = self.get_valid_sites()
        if site not in valid_sites_dict:
            raise ValueError(f"Invalid site {site!r}. Valid sites: {sorted(valid_sites_dict.keys())}")

        self.site = site
        self.site_num = valid_sites_dict[site]
        self.start_date = '20251001'
        self.gc_dir = Path(f"/hats/gc/{site}")
        self.export_dir = self.gc_dir / "results"
        self.response_type = 'height'

        # query raw molecule/analyte dicts
        self.molecules = self.query_molecules()
        analyte_rows = self.db.doquery(
            "SELECT display_name, param_num, channel "
            f"FROM hats.analyte_list WHERE inst_num = {self.inst_num};"
        )
        df_analytes = pd.DataFrame(analyte_rows)
        df_analytes['channel'] = df_analytes['channel'].fillna('').astype(str).str.lower().str.strip()
        df_analytes = df_analytes.sort_values(['channel', 'display_name'])
        df_analytes['display_name_ch'] = df_analytes.apply(
            lambda r: f"{r['display_name']} ({r['channel']})" if r['channel'] else r['display_name'],
            axis=1,
        )
        self.analytes = dict(zip(df_analytes['display_name_ch'], df_analytes['param_num']))
        self.analytes_inv = {
            int(v): k for k, v in self.analytes.items()
        }
        self.analytes_inv[None] = self.DEFAULT_ANALYTE_NAME
        self.port_config = self._load_port_config()
        self.norm = Normalizing(self.inst_id, self.STANDARD_PORT_NUM, 'port', self.response_type)
        # scale_assignment_history() cache -- see that method's docstring.
        self._scale_assignment_cache: dict = {}
        # Manual mole-fraction corrections -- see _load_mf_offsets()'s docstring.
        self.mf_offsets = self._load_mf_offsets()

    def get_valid_sites(self):
        """ Returns a dictionary of valid IE3 site codes and site numbers. """
        sql = "SELECT num, code FROM gmd.site WHERE code IN ('SMO', 'BRW', 'SPO', 'MLO');"
        df = pd.DataFrame(self.db.doquery(sql))
        if df.empty:
            return {}
        return dict(zip(df['code'].str.lower(), df['num']))

    def _load_port_config(self):
        """Load current port labels while retaining the dated configuration."""
        sql = """
            SELECT start_datetime, site_num, port_num, abbr, serial_number FROM ng_port_info pi 
            JOIN ng_port_inlet_types pt ON pi.port_type_num=pt.num;
        """
        df = pd.DataFrame(self.db.doquery(sql))
        if df.empty:
            self.port_config_history = None
            return None
            
        df['start_datetime'] = pd.to_datetime(df['start_datetime'], errors='coerce', utc=True)
        df = df.sort_values('start_datetime')
        df['label'] = df['serial_number'].fillna(df['abbr'])
        self.port_config_history = df[
            ['start_datetime', 'site_num', 'port_num', 'label']
        ].copy()
        config = df.drop_duplicates(subset=['site_num', 'port_num'], keep='last')
        return config[['site_num', 'port_num', 'label']]

    def _load_mf_offsets(self):
        """Load this instrument's manual mole-fraction corrections from
        hats.ng_insitu_mf_offsets, cached for the lifetime of this instance
        (same staleness tolerance already used for port_config_history and
        scale_assignment_history -- these change rarely and never mid-run).

        Each row is a documented, human-entered correction for a period
        where the instrument's response was known to be off by a fixed
        amount for reasons no cal-tank/method choice can fix (the tank(s)
        used were themselves fine; only the response during that window
        was wrong) -- e.g. a mole-sieve trap swap or a detector repair that
        shifted sensitivity without a compensating recalibration. See
        cats_set_mf_offset.py to add/list/remove rows.

        channel=NULL applies to every channel of that parameter_num.
        end_datetime=NULL means still in effect (open-ended).
        """
        rows = self.db.doquery(f"""
            SELECT num, parameter_num, channel, start_datetime, end_datetime,
                   offset_value, offset_type, reason, operator, entry_date
            FROM hats.ng_insitu_mf_offsets
            WHERE inst_num = {self.inst_num}
            ORDER BY parameter_num, start_datetime
        """) or []
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df['start_datetime'] = pd.to_datetime(df['start_datetime'], utc=True)
        df['end_datetime'] = pd.to_datetime(df['end_datetime'], utc=True)
        return df

    def _apply_mf_offsets(self, df):
        """Apply any hats.ng_insitu_mf_offsets correction covering each row's
        analysis time, added on top of whichever method calc_mole_fraction
        routed the row through (scale_simple/cal_fit/ref alike) -- the
        correction is independent of computation method by design, since
        it's compensating for the instrument's own response being off, not
        for a wrong tank/fit choice.

        Called from calc_mole_fraction() below for the normal dispatch path.
        CATS_batch.calc_mole_fraction_from_fits() (cats_batch.py) bypasses
        that dispatch entirely for its own --fits in-memory-fit-table path,
        so it calls this directly too -- any future alternate mole-fraction
        computation path needs the same call, or offsets silently stop
        applying for it."""
        if df.empty or 'mole_fraction' not in df.columns:
            return df
        offsets = getattr(self, 'mf_offsets', None)
        if offsets is None or offsets.empty:
            return df

        date_col = next(
            (col for col in ('analysis_datetime', 'analysis_time', 'run_time')
             if col in df.columns and df[col].notna().any()),
            None,
        )
        if date_col is None:
            return df

        df = df.copy()
        dates = pd.to_datetime(df[date_col], errors='coerce', utc=True)
        pnums = pd.to_numeric(df['parameter_num'], errors='coerce') if 'parameter_num' in df.columns else None
        channels = df['channel'] if 'channel' in df.columns else None

        for _, row in offsets.iterrows():
            mask = dates.notna() & (dates >= row['start_datetime'])
            if pd.notna(row['end_datetime']):
                mask &= dates < row['end_datetime']
            if pnums is not None:
                mask &= pnums.eq(row['parameter_num'])
            if row['channel'] and channels is not None:
                mask &= channels.eq(row['channel'])
            if not mask.any():
                continue
            if row['offset_type'] == 'multiplicative':
                df.loc[mask, 'mole_fraction'] = df.loc[mask, 'mole_fraction'] * row['offset_value']
            else:
                df.loc[mask, 'mole_fraction'] = df.loc[mask, 'mole_fraction'] + row['offset_value']
        return df

    def _apply_resp_corrections(self, df):
        """Multiply height by its hats.ng_insitu_resp_corrections factor.

        Called by load_data() and load_cal_week_data() before reference
        smoothing, so the ref, cal and air ports are all corrected the same
        way. A row with no factor is left alone (factor 1). The raw height
        is kept in `height_raw` and the factor in `resp_corr`.
        Factors are written by ie3_resp_correction.py (IE3 AC-cycle
        temperature model, 2026-05 onward)."""
        df['height_raw'] = df['height']
        df['resp_corr'] = 1.0
        if df.empty or 'mf_num' not in df.columns:
            return df
        mf = pd.to_numeric(df['mf_num'], errors='coerce').dropna()
        if mf.empty:
            return df
        rows = self.db.doquery(f"""
            SELECT ng_insitu_mole_fraction_num AS mf_num, factor
            FROM hats.ng_insitu_resp_corrections
            WHERE ng_insitu_mole_fraction_num BETWEEN {int(mf.min())} AND {int(mf.max())}
        """) or []
        if not rows:
            return df
        factors = pd.DataFrame(rows).set_index('mf_num')['factor'].astype(float)
        f = pd.to_numeric(df['mf_num'], errors='coerce').map(factors).fillna(1.0)
        df['resp_corr'] = f.to_numpy()
        df['height'] = df['height'] * df['resp_corr']
        return df

    def tank_serials_for_dates(self, port_num, dates):
        """Return the tank/label installed on *port_num* at each timestamp."""
        dates = pd.to_datetime(dates, errors='coerce', utc=True)
        result = pd.Series(None, index=dates.index, dtype='object')
        history = getattr(self, 'port_config_history', None)
        if history is None or history.empty:
            return result

        rows = history.loc[
            (history['site_num'] == self.site_num)
            & (history['port_num'] == int(port_num))
        ].dropna(subset=['start_datetime']).sort_values('start_datetime')
        if rows.empty:
            return result

        valid = dates.notna()
        if not valid.any():
            return result
        starts = rows['start_datetime'].astype('int64').to_numpy()
        positions = np.searchsorted(
            starts, dates.loc[valid].astype('int64').to_numpy(), side='right'
        ) - 1
        labels = rows['label'].to_numpy()
        resolved = np.full(len(positions), None, dtype=object)
        found = positions >= 0
        resolved[found] = labels[positions[found]]
        result.loc[valid] = resolved
        return result

    def tank_serial_for_port(self, port_num, when=None):
        """Return the tank/label installed on a port at *when* (latest by default)."""
        if when is not None:
            dates = pd.Series([when])
            return self.tank_serials_for_dates(port_num, dates).iat[0]

        if self.port_config is None:
            return None
        rows = self.port_config.loc[
            (self.port_config['site_num'] == self.site_num)
            & (self.port_config['port_num'] == int(port_num)),
            'label',
        ]
        return rows.iat[0] if not rows.empty else None

    def scale_assignment_history(self, serial, pnum):
        """Return current-scale assignment fills for one tank and parameter.

        Cached per (serial, pnum) for the lifetime of this instance.
        update_fits() calls this once per required cal port for EVERY week in
        its date range, and the same tank is typically installed for many
        consecutive weeks (often the whole range), so without caching the
        identical DB query gets reissued dozens to hundreds of times back to
        back -- this is the dominant cost of a multi-year update_fits() call
        (confirmed: a full 28-year BRW recalc and cats_cal_method_qc.py's
        repeated per-candidate-method recomputation were both bottlenecked
        here). A tank's assignment history doesn't change within one script
        run, so caching is safe; matches the same accepted staleness
        tolerance already used for port_config_history, loaded once at
        __init__ and never refreshed within a session either.

        N2O/SF6 (pnum in LEGACY_REFERENCE_SCALES -- "N2O and SF6 predate the
        consolidated hats.scale_assignments_view") get their assignment
        history MERGED from both hats.scale_assignments_view and
        reftank.scale_assignments_view, not hats-with-reftank-as-empty-only-
        fallback like every other gas. hats.scale_assignments_view having
        *a* row for a tank does not mean it has *complete* coverage: BRW SF6
        tank AAL070427 has only a 2021-2022 fill in hats, silently hiding a
        real 2004-onward fill that exists only in reftank -- the old
        "if not rows: fall back to reftank" logic never even looked at
        reftank once hats returned that one unrelated-era row. Every other
        gas keeps the original empty-only fallback: reftank is not the
        source of truth for them, only a last resort.
        """
        if not serial:
            return []
        cache_key = (str(serial), int(pnum))
        if cache_key in self._scale_assignment_cache:
            return self._scale_assignment_cache[cache_key]

        rows = self.db.doquery(f"""
            SELECT fill_code, start_date, end_date, coef0, unc_c0
            FROM hats.scale_assignments_view
            WHERE serial_number = '{str(serial).replace(chr(39), chr(39) + chr(39))}'
              AND parameter_num = {int(pnum)}
              AND current_scale = 1
              AND current_assignment = 1
            ORDER BY start_date
        """) or []
        hats_history = []
        for row in rows:
            end_date = row.get('end_date')
            if str(end_date) == '9999-12-31':
                end_date = None
            hats_history.append({
                'fill_code': row.get('fill_code'),
                'start_date': row.get('start_date'),
                'end_date': end_date,
                'coef0': float(row['coef0']),
                'unc_c0': float(row.get('unc_c0') or 0.0),
            })

        if int(pnum) in self.LEGACY_REFERENCE_SCALES:
            reference = self.reference_scale_assignment_history(serial, pnum)
            history = sorted(hats_history + reference, key=lambda r: r['start_date'])
            if not history:
                history = self.legacy_scale_assignment_history(serial, pnum)
        elif hats_history:
            history = hats_history
        else:
            # caldrift assignments are stored in reftank; older records may
            # additionally require the gas-specific legacy tables.
            reference = self.reference_scale_assignment_history(serial, pnum)
            history = reference if reference else self.legacy_scale_assignment_history(serial, pnum)

        history = self._apply_scale_assignment_source_overrides(serial, pnum, history)
        history = self._apply_unrecorded_fill_splits(serial, pnum, history)
        if self.APPLY_SCALE_DRIFT:
            history = self._attach_scale_drift(serial, pnum, history)
        history = self._apply_scale_assignment_factors(serial, pnum, history)

        self._scale_assignment_cache[cache_key] = history
        return history

    def _apply_scale_assignment_factors(self, serial, pnum, history):
        """Scale named fills by SCALE_ASSIGNMENT_FACTORS.

        Runs after drift is attached (the drift lookup matches on the
        stored coef0), so the factor scales the whole value: coef0, unc_c0
        and any drift terms.
        """
        out = []
        for row in history:
            spec = self.SCALE_ASSIGNMENT_FACTORS.get((str(serial), row.get('fill_code'), int(pnum)))
            if spec is None:
                out.append(row)
                continue
            factor, reason = spec
            row = dict(row, coef0=row['coef0'] * factor, unc_c0=row.get('unc_c0', 0.0) * factor,
                       factor=factor, comment=f"x{factor:g}: {reason} (SCALE_ASSIGNMENT_FACTORS)")
            if row.get('drift'):
                d = row['drift']
                row['drift'] = dict(d, coef1=d['coef1'] * factor, coef2=d['coef2'] * factor)
            out.append(row)
        return out

    def _apply_scale_assignment_source_overrides(self, serial, pnum, history):
        """Fill in fill_codes with no real assignment via SCALE_ASSIGNMENT_SOURCE_OVERRIDES.

        See the class-level map's docstring comment for why this exists --
        it's a named, per-tank/fill exception, not a general cross-scale
        fallback. Only fills absent from `history` are borrowed, so a real
        pnum=114 measurement later added for this fill takes precedence
        automatically (the override becomes dead code, not a conflict).
        """
        covered_fills = {row['fill_code'] for row in history}
        borrowed = []
        for (o_serial, o_fill, o_pnum), source_pnum in self.SCALE_ASSIGNMENT_SOURCE_OVERRIDES.items():
            if o_serial != str(serial) or o_pnum != int(pnum) or o_fill in covered_fills:
                continue
            source_history = self.scale_assignment_history(serial, source_pnum)
            for row in source_history:
                if row['fill_code'] != o_fill:
                    continue
                borrowed_row = dict(row)
                borrowed_row['comment'] = (
                    f"borrowed from pnum {source_pnum} "
                    f"(SCALE_ASSIGNMENT_SOURCE_OVERRIDES)"
                )
                borrowed.append(borrowed_row)
        if not borrowed:
            return history
        return sorted(history + borrowed, key=lambda r: r['start_date'])

    def _apply_unrecorded_fill_splits(self, serial, pnum, history):
        """Split a fill at an unrecorded refill via UNRECORDED_FILL_SPLITS.

        The pre-refill part is inserted as its own row, so the date lookup
        (latest start_date <= analysis date) picks it before split_date and
        the caldrift row after it.
        """
        for (o_serial, o_fill, o_pnum), spec in self.UNRECORDED_FILL_SPLITS.items():
            split, coef0, unc, window = spec[:4]
            after_value = spec[4:6] if len(spec) >= 6 else None
            if o_serial != str(serial) or o_pnum != int(pnum):
                continue
            lo, hi = (pd.Timestamp(d).date() for d in window)
            if any(lo <= pd.Timestamp(r['start_date']).date() <= hi for r in history):
                continue  # the real fill record exists now
            fill_rows = [r for r in history if r['fill_code'] == o_fill]
            if not fill_rows:
                continue
            rest = [r for r in history if r['fill_code'] != o_fill]
            fill = dict(fill_rows[-1])
            before = dict(fill, coef0=coef0, unc_c0=unc, end_date=None,
                          comment='pre-refill value (UNRECORDED_FILL_SPLITS)')
            after = dict(fill, start_date=pd.Timestamp(split).date())
            if after_value is not None:
                after.update(coef0=after_value[0], unc_c0=after_value[1],
                             comment='post-refill value (UNRECORDED_FILL_SPLITS)')
            history = sorted(rest + [before, after], key=lambda r: r['start_date'])
        return history

    @staticmethod
    def decimal_year(when):
        """Leap-aware decimal year, as ccg_dates.decimalDate (caldrift's tzero)."""
        t = pd.Timestamp(when)
        if t.tzinfo is not None:
            t = t.tz_convert(None)
        start = pd.Timestamp(year=t.year, month=1, day=1)
        seconds = 3.16224e7 if t.is_leap_year else 3.1536e7
        return t.year + (t - start).total_seconds() / seconds

    @classmethod
    def fill_value_at(cls, fill, when, key='coef0'):
        """fill[key], with the fill's approved drift applied to coef0 at *when*."""
        value = fill.get(key)
        drift = fill.get('drift') if key == 'coef0' else None
        if drift is None or value is None or when is None or pd.isna(when):
            return value
        x = cls.decimal_year(when) - drift['tzero']
        return float(value) + drift['coef1'] * x + drift['coef2'] * x * x

    def _tank_periods(self, serial):
        """(start, end) timestamps when *serial* sat on any port at this site."""
        history = getattr(self, 'port_config_history', None)
        if history is None or history.empty:
            return []
        rows = history.loc[history['site_num'] == self.site_num].sort_values('start_datetime')
        periods = []
        for _, port_rows in rows.groupby('port_num'):
            port_rows = port_rows.reset_index(drop=True)
            ends = port_rows['start_datetime'].shift(-1)
            for i, r in port_rows.iterrows():
                if r['label'] == serial:
                    end = ends.iat[i] if pd.notna(ends.iat[i]) else pd.Timestamp.now(tz='UTC')
                    periods.append((r['start_datetime'], end))
        return periods

    def _attach_scale_drift(self, serial, pnum, history):
        """Attach caldrift's drift terms to fills that pass the drift gate."""
        if not history:
            return history
        esc = str(serial).replace("'", "''")
        rows = []
        for view in ('hats.scale_assignments_view', 'reftank.scale_assignments_view'):
            rows += self.db.doquery(f"""
                SELECT fill_code, coef0, tzero, coef1, coef2, n FROM {view}
                WHERE serial_number = '{esc}' AND parameter_num = {int(pnum)}
                  AND current_scale = 1 AND current_assignment = 1
            """) or []
        terms = {}
        for r in rows:
            if r.get('tzero') is None:
                continue
            key = (r['fill_code'], round(float(r['coef0']), 6))
            terms.setdefault(key, r)
        split_fills = {f for (s, f, p) in self.UNRECORDED_FILL_SPLITS if s == str(serial) and p == int(pnum)}
        periods = self._tank_periods(str(serial))
        if not hasattr(self, 'drift_decisions'):
            self.drift_decisions = []
        out = []
        for fill in history:
            fill = dict(fill)
            fill.pop('drift', None)
            r = terms.get((fill['fill_code'], round(float(fill['coef0']), 6)))
            coef1 = float(r.get('coef1') or 0) if r else 0.0
            coef2 = float(r.get('coef2') or 0) if r else 0.0
            if r is None or (coef1 == 0 and coef2 == 0):
                out.append(fill)
                continue
            f_start = pd.Timestamp(fill['start_date'], tz='UTC')
            f_end = (pd.Timestamp(fill['end_date'], tz='UTC') + pd.Timedelta('1D')
                     if fill.get('end_date') is not None else pd.Timestamp.now(tz='UTC'))
            used = [(max(a, f_start), min(b, f_end)) for a, b in periods if a < f_end and b > f_start]
            decision = {'serial': str(serial), 'fill_code': fill['fill_code'], 'pnum': int(pnum),
                        'n': r.get('n'), 'coef0': float(fill['coef0']), 'coef1': coef1,
                        'coef2': coef2, 'tzero': float(r['tzero']), 'max_pct': None}
            if not used:
                decision['result'] = 'not on this instrument'
            else:
                tz0 = float(r['tzero'])
                xs = [self.decimal_year(t) - tz0 for a, b in used for t in (a, b)]
                if coef2 != 0:
                    vertex = -coef1 / (2 * coef2)
                    if min(xs) < vertex < max(xs):
                        xs.append(vertex)
                max_pct = 100 * max(abs(coef1 * x + coef2 * x * x) for x in xs) / abs(float(fill['coef0']))
                decision['max_pct'] = round(max_pct, 2)
                if ((str(serial), fill['fill_code'], int(pnum)) in self.DRIFT_EXCLUDE
                        or (str(serial), fill['fill_code'], None) in self.DRIFT_EXCLUDE):
                    decision['result'] = 'excluded'
                elif fill['fill_code'] in split_fills:
                    decision['result'] = 'unrecorded-fill split'
                elif ((r.get('n') or 0) < self.DRIFT_MIN_N
                        and (str(serial), fill['fill_code'], int(pnum)) not in self.DRIFT_INCLUDE):
                    decision['result'] = f"n<{self.DRIFT_MIN_N}"
                elif max_pct > self.DRIFT_MAX_PCT:
                    decision['result'] = f">{self.DRIFT_MAX_PCT:g}%"
                else:
                    decision['result'] = 'applied'
                    fill['drift'] = {'tzero': tz0, 'coef1': coef1, 'coef2': coef2}
            self.drift_decisions.append(decision)
            out.append(fill)
        return out

    def scale_assignment_values_for_dates(self, serial, pnum, dates, key='coef0'):
        """Resolve an assignment value for each date without repeated DB queries."""
        dates = pd.to_datetime(dates, errors='coerce', utc=True)
        result = pd.Series(np.nan, index=dates.index, dtype='float64')
        history = self.scale_assignment_history(serial, pnum)
        if not history:
            return result

        starts = pd.to_datetime(
            [row['start_date'] for row in history], errors='coerce', utc=True
        )
        valid = dates.notna()
        positions = np.searchsorted(
            starts.astype('int64'), dates.loc[valid].astype('int64'), side='right'
        ) - 1
        for idx, pos in zip(dates.loc[valid].index, positions):
            if pos < 0:
                continue
            row = history[int(pos)]
            end_date = row.get('end_date')
            if end_date is not None and dates.at[idx].date() > pd.Timestamp(end_date).date():
                continue
            result.at[idx] = float(self.fill_value_at(row, dates.at[idx], key))
        return result

    def query_return_run_list(self, runtype=None, start_date=None, end_date=None):
        """Return run_time list for IE3 from ng_insitu_analysis."""
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d")

        # Hide the pre-production test window (IE3 only; None for CATS).
        floor = f"AND run_time >= '{self.DATA_START_DATE}'" if self.DATA_START_DATE else ""

        sql = f"""
            SELECT DISTINCT run_time
            FROM hats.ng_insitu_analysis
            WHERE inst_num = {self.inst_num}
                AND site_num = (SELECT num FROM gmd.site WHERE lower(code) = '{self.site}')
                AND run_time BETWEEN '{start_date}' AND '{end_date}'
                {floor}
            ORDER BY run_time;
        """
        df = pd.DataFrame(self.db.doquery(sql))
        if df.empty:
            return []
        df['run_time'] = pd.to_datetime(df['run_time']).dt.strftime('%Y-%m-%d %H:%M:%S')
        return df['run_time'].to_list()

    def load_data(
        self,
        pnum,
        channel=None,
        run_type_num=None,
        start_date=None,
        end_date=None,
        site_num=None,
        verbose=True,
    ):
        """Load data from ng_insitu tables with date filtering.

        Args:
            pnum (int): Parameter number to filter data.
            channel (str, optional): Channel to filter data. Defaults to None.
            start_date (str, optional): Start date in YYMM format. Defaults to None.
            end_date (str, optional): End date in YYMM format. Defaults to None.
            site_num (int, optional): Site number filter. Defaults to None.
        """
        if pnum is None:
            pnum = self._default_pnum()
            if pnum is None:
                if verbose:
                    print(
                        "IE3 load_data called with pnum=None and no default analyte found; "
                        "returning empty DataFrame."
                    )
                return pd.DataFrame()
        if isinstance(start_date, str) and " (" in start_date:
            start_date = start_date.split(" (")[0]
        if isinstance(end_date, str) and " (" in end_date:
            end_date = end_date.split(" (")[0]

        if end_date is None:
            end_date = datetime.today()
        elif len(end_date) == 4:
            end_date = datetime.strptime(end_date, "%y%m")
            end_date = (end_date + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d 23:59:59")

        if start_date is None:
            start_date = end_date - timedelta(days=30)
        elif len(start_date) == 4:
            start_date = datetime.strptime(start_date, "%y%m")
            start_date = start_date.strftime("%Y-%m-01")

        channel_str = f"AND channel = '{channel}'" if channel else ""
        if site_num is None:
            site_num = self.site_num
        site_str = f"AND site_num = {site_num}" if site_num is not None else ""

        if verbose:
            print(f"Loading {self.inst_id.upper()} data from {start_date} to {end_date} for parameter {pnum}")

        if str(start_date) == str(end_date):
            time_filter = f"AND run_time = '{start_date}'"
        else:
            time_filter = f"AND analysis_time BETWEEN '{start_date}' AND '{end_date}'"

        query = f"""
            SELECT
                analysis_num,
                mf_num,
                analysis_time,
                run_time,
                site_num,
                inst_num,
                port,
                parameter_num,
                channel,
                ng_response_id,
                height,
                area,
                retention_time,
                mole_fraction,
                unc,
                rejected,
                sample_loop_temp,
                sample_loop_pressure,
                sample_loop_flow,
                detrend_method_num,
                mf_method_num
            FROM hats.ng_insitu_data_view
            WHERE inst_num = {self.inst_num}
                AND parameter_num = {pnum}
                {channel_str}
                {site_str}
                AND (height IS NULL OR height <> -999)
                {time_filter}
            ORDER BY analysis_time;
        """
        df = pd.DataFrame(self.db.doquery(query))
        if df.empty:
            if verbose:
                print(f"No data found for parameter {pnum} in the specified date range.")
            return pd.DataFrame()

        df['analysis_time'] = pd.to_datetime(df['analysis_time'], errors='raise', utc=True)
        df['analysis_datetime'] = df['analysis_time']
        df['run_time'] = pd.to_datetime(df['run_time'], errors='raise', utc=True)
        df['parameter_num'] = df['parameter_num'].astype(int)
        df['run_type_num'] = 0  # IE3 doesn't have run types, so set to 0 or some default
        df['height'] = df['height'].astype(float)
        df['area'] = df['area'].astype(float)
        df['retention_time'] = df['retention_time'].astype(float)

        df['rejected'] = df['rejected'].fillna(0).astype(int)
        df['detrend_method_num'] = df['detrend_method_num'].fillna(5).astype(int)
        df['mf_method_num'] = df['mf_method_num'].fillna(self.default_mf_method(pnum)).astype(int)
        df = self._apply_resp_corrections(df)
        df = self.norm.merge_smoothed_data(df)
        df = self.add_port_labels(df)

        return df.sort_values('analysis_datetime')

    def load_calcurves(self, pnum, channel, earliest_run):
        """Load stored weekly response fits for IE3/CATS calibration plots."""
        scale_num = self.qurey_return_scale_num(pnum)
        earliest = pd.Timestamp(earliest_run).normalize().strftime('%Y-%m-%d %H:%M:%S')
        channel_clause = f"AND channel = '{channel}'" if channel is not None else ''
        rows = self.db.doquery(f"""
            SELECT id, run_date, serial_number, coef0, coef1, coef2, coef3, function, flag
            FROM hats.ng_response
            WHERE inst_num = {self.inst_num}
              AND scale_num = {scale_num}
              {channel_clause}
              AND run_date >= '{earliest}'
            ORDER BY run_date DESC
        """) or []
        df = pd.DataFrame(rows)
        if not df.empty:
            df['flag'] = pd.to_numeric(df['flag'], errors='coerce').fillna(1).astype(int)
        return df

    def _default_pnum(self) -> int | None:
        """Return a default parameter number for IE3."""
        if self.DEFAULT_ANALYTE_NAME in self.analytes:
            return self.analytes[self.DEFAULT_ANALYTE_NAME]
        sql = (
            "SELECT display_name, param_num "
            "FROM hats.analyte_list "
            f"WHERE inst_num = {self.inst_num} "
            f"AND channel = '{self.DEFAULT_ANALYTE_CHANNEL}' "
            "AND display_name LIKE 'CFC11%' "
            "ORDER BY display_name "
            "LIMIT 1;"
        )
        rows = self.db.doquery(sql)
        if rows:
            return rows[0]["param_num"]
        return None

    def return_preferred_channel(self) -> pd.DataFrame:
        """Return preferred channel assignments from hats.ng_preferred_channel for this instrument."""
        sql = """
        SELECT inst_num, parameter_num, start_date, channel
        FROM hats.ng_preferred_channel
        WHERE inst_num = %s
        ORDER BY parameter_num, start_date
        """
        return pd.DataFrame(self.db.doquery(sql, (self.inst_num,)))

    def upsert_calibrations(self, df, parameter_num):
        """IE3 does not write to hats.calibrations."""
        return

    def upsert_mole_fractions(self, df, response_id=None):
        """
        Update mole_fraction, unc, ng_response_id, detrend_method_num, and
        mf_method_num in hats.ng_insitu_mole_fractions.
        Overrides the base class which writes to ng_mole_fractions (wrong table for IE3).
        """
        if df.empty or 'mole_fraction' not in df.columns:
            return
        df = df.copy()
        df['mole_fraction'] = (
            pd.to_numeric(df['mole_fraction'], errors='coerce')
            .replace([np.inf, -np.inf], np.nan)
            .round(5)
        )
        if 'mf_method_num' not in df.columns:
            df['mf_method_num'] = df['parameter_num'].map(self.default_mf_method)
        else:
            missing = df['mf_method_num'].isna()
            if missing.any():
                df.loc[missing, 'mf_method_num'] = df.loc[missing, 'parameter_num'].map(self.default_mf_method)
        if 'unc' not in df.columns:
            df['unc'] = np.nan
        if 'ng_response_id' not in df.columns:
            df['ng_response_id'] = None
        # A key listed twice keeps its last row, as the old one-UPDATE-per-row loop did.
        df = df.drop_duplicates(['analysis_num', 'parameter_num', 'channel'], keep='last')
        rows = [
            (
                int(r.analysis_num),
                int(r.parameter_num),
                None if pd.isna(r.channel) else str(r.channel),
                None if pd.isna(r.mole_fraction) else float(r.mole_fraction),
                None if pd.isna(r.unc) else float(r.unc),
                None if pd.isna(r.ng_response_id) else int(r.ng_response_id),
                int(r.detrend_method_num),
                int(r.mf_method_num),
            )
            for r in df[['analysis_num', 'parameter_num', 'channel', 'mole_fraction', 'unc',
                         'ng_response_id', 'detrend_method_num', 'mf_method_num']].itertuples(index=False)
        ]
        for i in range(0, len(rows), self.MF_UPDATE_CHUNK):
            chunk = rows[i:i + self.MF_UPDATE_CHUNK]
            self.db.doquery(self._mf_update_sql(len(chunk)), [v for row in chunk for v in row])

    # Rows per UPDATE in upsert_mole_fractions(). One UPDATE per row cost ~60 s for a
    # 5-year CATS gas (~85k round trips); a joined UPDATE of a few thousand rows is one.
    MF_UPDATE_CHUNK = 2000

    @staticmethod
    def _mf_update_sql(n):
        """UPDATE joining ng_insitu_mole_fractions to n literal rows on its unique key
        (analysis_num, parameter_num, channel). Like a plain UPDATE it never inserts: a key
        with no row is skipped, and a NULL channel matches nothing."""
        cols = ('analysis_num', 'parameter_num', 'channel', 'mole_fraction', 'unc',
                'ng_response_id', 'detrend_method_num', 'mf_method_num')
        first = 'SELECT ' + ', '.join(f'%s AS {c}' for c in cols)
        rest = ' UNION ALL SELECT ' + ', '.join(['%s'] * len(cols))
        return f"""
            UPDATE hats.ng_insitu_mole_fractions m
            JOIN ({first}{rest * (n - 1)}) v
              ON m.analysis_num = v.analysis_num
             AND m.parameter_num = v.parameter_num
             AND m.channel = v.channel
            SET m.mole_fraction = v.mole_fraction, m.unc = v.unc,
                m.ng_response_id = v.ng_response_id,
                m.detrend_method_num = v.detrend_method_num,
                m.mf_method_num = v.mf_method_num"""

    def update_flags_all_analytes(self, pending_adds, pending_removes=None, targets=None):
        """
        Propagate reject-tag changes to all parameter rows sharing the same analysis_num.
        Overrides the base class which joins on ng_mole_fractions/ng_analysis (wrong tables for IE3).
        Both arguments map analysis_num -> set of tag_nums (adds / removals).
        targets: [(parameter_num, channel or None)] to limit it to some analytes; None = every analyte.
        """
        only, only_params = self._analyte_filter(targets)
        for tag_num, analysis_nums in self._pending_tags_by_tag(pending_adds).items():
            placeholders = ','.join(['%s'] * len(analysis_nums))
            sql_set = f"""
                INSERT IGNORE INTO hats.ng_insitu_mole_fraction_tags (
                    ng_insitu_mole_fraction_num,
                    tag_num
                )
                SELECT mf.num, %s
                FROM hats.ng_insitu_mole_fractions mf
                WHERE mf.analysis_num IN ({placeholders}){only};
            """
            self.db.doquery(sql_set, [tag_num, *analysis_nums, *only_params])

        for tag_num, analysis_nums in self._pending_tags_by_tag(pending_removes).items():
            placeholders = ','.join(['%s'] * len(analysis_nums))
            sql_del = f"""
                DELETE t FROM hats.ng_insitu_mole_fraction_tags t
                JOIN hats.ng_insitu_mole_fractions mf ON t.ng_insitu_mole_fraction_num = mf.num
                WHERE t.tag_num = %s
                AND mf.analysis_num IN ({placeholders}){only};
            """
            self.db.doquery(sql_del, [tag_num, *analysis_nums, *only_params])

    @staticmethod
    def _scale_simple_fill_coef0(fills, date):
        """Return coef0 from *fills* (scale_assignment_history() output) for
        the fill active on *date*, or None if no fill covers it.

        A fill is active only while start_date <= date <= end_date (no
        end_date means still open/current) -- if the most-recent-by-
        start_date applicable fill has already expired by *date*, that's a
        real gap, not a reason to fall back to an older, less-relevant fill.
        Same semantics as ie3_cal_test._fill_value_for_date(), inlined here
        to avoid importing that module from logos_instruments_insitu (which
        it itself imports IE3_Instrument from).
        """
        d = date.date() if hasattr(date, 'date') else date
        for fill in reversed(fills):
            if fill['start_date'] <= d:
                end_date = fill.get('end_date')
                if end_date is not None:
                    end_d = end_date.date() if hasattr(end_date, 'date') else pd.Timestamp(end_date).date()
                    if d > end_d:
                        return None
                return IE3_Instrument.fill_value_at(fill, date)
        return None

    def calc_mole_fraction_scale_simple(self, df):
        """Compute mole_fraction = normalized_resp * coef0 from hats.scale_assignments.

        Resolves the tank on STANDARD_PORT_NUM (port 5) *per row*, by date, via
        tank_serials_for_dates() -- matching the CAL1_PORT/CAL2_PORT pattern in
        _ie3_cal_tank_coefs_for_run(). port_config alone only ever names the
        CURRENT tank on the port, which silently mis-assigns coef0 for any row
        predating the most recent tank swap on port 5 (port 5 historically
        never changed tanks, so this was latent until it first did).

        Coefficients come from scale_assignment_history() (cached per
        (serial, pnum) for this instance's lifetime) plus an in-memory
        fill lookup per row, rather than one scale_assignments() DB query
        per row/timestamp -- the latter made a live GUI mole-fraction fill
        of ~800 cal/ref-port rows take upwards of 40s (one query per unique
        analysis timestamp, since ref-port data arrives at dense, almost
        never-repeating timestamps).

        This is a temporary calculation path until a proper IE3 response
        calibration is in place.
        """
        if df.empty:
            df_out = df.copy()
            df_out['mole_fraction'] = pd.Series(dtype='float64')
            return df_out

        pnum = int(df['parameter_num'].iat[0])

        date_col = next(
            (col for col in ('analysis_datetime', 'analysis_time', 'run_time')
             if col in df.columns and df[col].notna().any()),
            None,
        )
        if date_col is None:
            out = df.copy()
            out['mole_fraction'] = np.nan
            return out

        dates = pd.to_datetime(df[date_col], errors='coerce')
        ref_tanks = self.tank_serials_for_dates(self.STANDARD_PORT_NUM, dates)

        out = df.copy()
        out['mole_fraction'] = np.nan
        for ref_tank in ref_tanks.dropna().unique():
            rows_mask = ref_tanks == ref_tank
            fills = self.scale_assignment_history(ref_tank, pnum)
            if not fills:
                continue
            row_dates = dates.loc[rows_mask]
            coef0_per_row = row_dates.map(
                lambda d: self._scale_simple_fill_coef0(fills, d) if pd.notna(d) else None
            )
            valid = coef0_per_row.notna()
            idx = row_dates.index[valid]
            out.loc[idx, 'mole_fraction'] = (
                out.loc[idx, 'normalized_resp'] * coef0_per_row.loc[idx].astype(float)
            )
        return out

    def calc_mole_fraction(self, df, fits=None):
        """Route by mf_method_num: method 1 → scale_simple; 2/3/4 → cal_fit.
        fits: a stored_fits()-shaped table to use in place of the stored ones (the web page's preview of a refit).

        Rows with a NULL mf_method_num (never recorded) default per-row to
        default_mf_method(parameter_num) -- cal12 for most analytes, not a
        flat 1/ref -- so an unset method doesn't silently mean "ref".
        """
        if df.empty:
            out = df.copy()
            out['mole_fraction'] = pd.Series(dtype='float64')
            return out

        df = df.copy()
        if 'mf_method_num' not in df.columns:
            df['mf_method_num'] = np.nan
        missing = df['mf_method_num'].isna()
        if missing.any():
            df.loc[missing, 'mf_method_num'] = df.loc[missing, 'parameter_num'].map(self.default_mf_method)
        df['mf_method_num'] = df['mf_method_num'].astype(int)

        method_nums = df['mf_method_num'].unique()
        if len(method_nums) == 1 and method_nums[0] == 1:
            return self._apply_mf_offsets(self.calc_mole_fraction_scale_simple(df))

        parts = []
        for method, grp in df.groupby('mf_method_num'):
            if method == 1:
                parts.append(self.calc_mole_fraction_scale_simple(grp))
            else:
                parts.append(self.calc_mole_fraction_cal_fit(grp, fits=fits))
        return self._apply_mf_offsets(pd.concat(parts).sort_values('analysis_datetime'))

    def stored_fits(self, pnum, channel):
        """The weekly fits in hats.ng_response for this analyte and channel, by run_date: id, run_date (UTC), coef0,
        coef1, unc_fit, sigma_ref.  Empty when there is no current scale or no fit."""
        cols = ['id', 'run_date', 'coef0', 'coef1', 'unc_fit', 'sigma_ref']
        scale_rows = self.db.doquery(
            f"SELECT idx FROM reftank.scales WHERE parameter_num={int(pnum)} AND current=1"
        )
        if not scale_rows:
            return pd.DataFrame(columns=cols)
        rows = self.db.doquery(f"""
            SELECT id, run_date, coef0, coef1, unc_fit, sigma_ref
            FROM hats.ng_response
            WHERE inst_num = {self.inst_num}
              AND site = '{self.site}'
              AND channel = '{channel}'
              AND scale_num = {int(scale_rows[0]['idx'])}
            ORDER BY run_date
        """)
        if not rows:
            return pd.DataFrame(columns=cols)
        out = pd.DataFrame(rows)
        out['run_date'] = pd.to_datetime(out['run_date'], utc=True)
        return out

    def calc_mole_fraction_cal_fit(self, df, fits=None):
        """Compute mole_fraction from a stored ng_response weekly cal fit.

        For each row, finds the most recent ng_response row with
        run_date <= analysis_date for (inst_num, site, channel, scale_num).
        fits replaces the stored table (see stored_fits) when given.

        method 2 (cal12): mf = coef1 * normalized_resp + coef0
        method 3 (cal1):  mf = coef1 * normalized_resp
        method 4 (cal2):  mf = coef1 * normalized_resp
        """
        if df.empty:
            out = df.copy()
            out['mole_fraction'] = pd.Series(dtype='float64')
            out['unc'] = pd.Series(dtype='float64')
            out['ng_response_id'] = pd.Series(dtype='object')
            return out

        pnum = int(df['parameter_num'].iat[0])
        channel = str(df['channel'].iat[0])

        if fits is None:
            fits = self.stored_fits(pnum, channel)
        if fits is None or fits.empty:
            out = df.copy()
            out['mole_fraction'] = np.nan
            out['unc'] = np.nan
            out['ng_response_id'] = None
            return out

        fits = fits.copy()
        fits['run_date'] = pd.to_datetime(fits['run_date'], utc=True)
        fits = fits.sort_values('run_date', kind='stable').reset_index(drop=True)

        out = df.copy()
        # Each row takes the latest fit at or before its analysis time (searchsorted on the sorted fit dates; of fits
        # with the same date, the last one), as the per-row loop this replaces did.
        fit_ns = fits['run_date'].dt.tz_convert('UTC').dt.tz_localize(None).to_numpy('datetime64[ns]')
        when = pd.to_datetime(df['analysis_datetime'], utc=True).dt.tz_convert('UTC').dt.tz_localize(None).to_numpy('datetime64[ns]')
        pos = np.searchsorted(fit_ns, when, side='right') - 1
        resp = pd.to_numeric(df['normalized_resp'], errors='coerce').to_numpy(dtype=float)
        ok = (pos >= 0) & np.isfinite(resp)
        at = np.clip(pos, 0, None)
        coef0 = pd.to_numeric(fits['coef0'], errors='coerce').to_numpy(dtype=float)[at]
        coef1 = pd.to_numeric(fits['coef1'], errors='coerce').to_numpy(dtype=float)[at]
        unc_fit = pd.to_numeric(fits['unc_fit'], errors='coerce').to_numpy(dtype=float)[at]
        sigma_ref = pd.to_numeric(fits['sigma_ref'], errors='coerce').to_numpy(dtype=float)[at]
        if 'mf_method_num' in df.columns:
            method = pd.to_numeric(df['mf_method_num'], errors='coerce').fillna(2).to_numpy(dtype=float)
        else:
            method = np.full(len(df), 2.0)
        value = np.where(method == 2, coef1 * resp + coef0, coef1 * resp)
        err = np.sqrt(unc_fit ** 2 + (coef1 * sigma_ref) ** 2)
        ids = fits['id'].to_numpy()[at]
        mf = pd.Series(np.where(ok, value, np.nan), index=df.index, dtype=float)
        unc = pd.Series(np.where(ok, err, np.nan), index=df.index, dtype=float)
        rid = pd.Series(np.where(ok, ids.astype(float), np.nan), index=df.index, dtype=object)
        rid = rid.map(lambda v: int(v) if v == v else v)

        out['mole_fraction'] = mf
        out['unc'] = unc
        out['ng_response_id'] = rid
        return out

    def nearby_response_fits(self, pnum, channel, week_start, n=5):
        """Return the n stored hats.ng_response weekly fits nearest in time to
        week_start (excluding week_start itself) for this analyte/channel.

        Used by the calibration view's "Other Curves" overlay to compare fit
        stability across nearby weeks. Only meaningful for methods that store
        an ng_response fit (cal12/cal1/cal2); returns an empty frame if no
        scale or no other fits are found.
        """
        cols = ['run_date', 'coef0', 'coef1']
        scale_rows = self.db.doquery(
            f"SELECT idx FROM reftank.scales WHERE parameter_num={pnum} AND current=1"
        )
        if not scale_rows:
            return pd.DataFrame(columns=cols)
        scale_num = int(scale_rows[0]['idx'])

        rows = self.db.doquery(f"""
            SELECT run_date, coef0, coef1
            FROM hats.ng_response
            WHERE inst_num = {self.inst_num}
              AND site = '{self.site}'
              AND channel = '{channel}'
              AND scale_num = {scale_num}
            ORDER BY run_date
        """)
        if not rows:
            return pd.DataFrame(columns=cols)

        fits = pd.DataFrame(rows)
        fits['run_date'] = pd.to_datetime(fits['run_date'])
        target = pd.Timestamp(week_start)
        fits = fits.loc[fits['run_date'] != target].copy()
        if fits.empty:
            return fits
        fits['_dt'] = (fits['run_date'] - target).abs()
        return fits.sort_values('_dt').head(n).drop(columns='_dt')

    def upsert_ng_response(self, inst_num, site, run_date, channel, scale_num,
                           coef0, coef1, unc_fit, sigma_ref, serial_number):
        """Insert or update a weekly cal fit row in hats.ng_response.

        Uniqueness key: (inst_num, site, run_date, channel, scale_num).
        Returns the row id.
        """
        run_date_str = pd.Timestamp(run_date).strftime('%Y-%m-%d %H:%M:%S')
        existing = self.db.doquery(f"""
            SELECT id FROM hats.ng_response
            WHERE inst_num = {inst_num}
              AND site = '{site}'
              AND run_date = '{run_date_str}'
              AND channel = '{channel}'
              AND scale_num = {scale_num}
        """)
        if existing:
            row_id = existing[0]['id']
            self.db.doquery(f"""
                UPDATE hats.ng_response
                SET coef0={coef0}, coef1={coef1}, coef2=0, coef3=0,
                    unc_fit={unc_fit}, sigma_ref={sigma_ref},
                    serial_number='{serial_number}', function='poly', flag='.'
                WHERE id={row_id}
            """)
        else:
            self.db.doquery(f"""
                INSERT INTO hats.ng_response
                    (inst_num, site, run_date, channel, scale_num,
                     coef0, coef1, coef2, coef3, unc_fit, sigma_ref,
                     serial_number, function, flag)
                VALUES
                    ({inst_num}, '{site}', '{run_date_str}', '{channel}', {scale_num},
                     {coef0}, {coef1}, 0, 0, {unc_fit}, {sigma_ref},
                     '{serial_number}', 'poly', '.')
            """)
            row = self.db.doquery(f"""
                SELECT id FROM hats.ng_response
                WHERE inst_num = {inst_num}
                  AND site = '{site}'
                  AND run_date = '{run_date_str}'
                  AND channel = '{channel}'
                  AND scale_num = {scale_num}
            """)
            row_id = row[0]['id'] if row else None
        return row_id

    def query_cal_run_dates(self, pnum, channel, start_date=None, end_date=None):
        """Return list of weekly cal fit dates from ng_response for this site/channel.

        Used by the logos_data run selector to add '(Cal)' entries.
        Returns list of 'YYYY-MM-DD HH:MM:SS' strings.
        """
        scale_rows = self.db.doquery(
            f"SELECT idx FROM reftank.scales WHERE parameter_num={pnum} AND current=1"
        )
        if not scale_rows:
            return []
        scale_num = int(scale_rows[0]['idx'])

        channel_str = channel or ''
        date_filter = ""
        if start_date:
            date_filter += f" AND run_date >= '{start_date}'"
        if end_date:
            date_filter += f" AND run_date <= '{end_date}'"

        rows = self.db.doquery(f"""
            SELECT run_date FROM hats.ng_response
            WHERE inst_num = {self.inst_num}
              AND site = '{self.site}'
              AND channel = '{channel_str}'
              AND scale_num = {scale_num}
              {date_filter}
            ORDER BY run_date
        """)
        if not rows:
            return []
        return [
            pd.Timestamp(r['run_date']).strftime('%Y-%m-%d %H:%M:%S')
            for r in rows
        ]

    def default_mf_method(self, pnum):
        """Default calibration method for an analyte with no recorded value.

        CCl4 (pnum 37) defaults to cal1 (single tank through origin); every
        other analyte defaults to cal12 (2-point fit).
        """
        return self.MF_METHOD_CAL1 if int(pnum) == 37 else self.MF_METHOD_CAL12

    def uses_ng_response_fit(self, method_num):
        """True if the method builds a stored weekly ng_response fit (2/3/4).
        Method 1 (ref / scale-simple) computes mole fractions directly from the
        reference tank coef0 and stores no fit."""
        return int(method_num) in self.NG_RESPONSE_METHODS

    def fit_params_for_method(self, method_num):
        """Map an mf_method_num to (force_zero, single_port) for a weekly fit.

        cal12 -> 2-point fit through both cal tanks (force_zero=False, no single
        port); cal1 -> through origin on CAL1_PORT (9); cal2 -> through origin on
        CAL2_PORT (1).
        """
        m = int(method_num)
        if m == self.MF_METHOD_CAL1:
            return True, self.CAL1_PORT
        if m == self.MF_METHOD_CAL2:
            return True, self.CAL2_PORT
        return False, None

    def ref_tank_serial(self, when=None):
        """Serial number of the reference tank on STANDARD_PORT_NUM (port 5)
        at *when* (latest/current tank by default).

        Pass *when* (a date/Timestamp) to resolve the tank that was actually
        installed at that time -- port 5 has changed tanks (e.g. CC736483
        replacing the prior tank at SMO in 2026-09), so the current-tank
        default is only correct for present-day lookups.
        """
        if when is not None:
            return self.tank_serial_for_port(self.STANDARD_PORT_NUM, when=when)
        if self.port_config is None:
            return None
        mask = ((self.port_config['site_num'] == self.site_num)
                & (self.port_config['port_num'] == self.STANDARD_PORT_NUM))
        rows = self.port_config.loc[mask, 'label']
        return rows.iat[0] if not rows.empty else None

    def ref_tank_coef0(self, pnum, when=None):
        """Reference-tank coef0 (assigned value) for this parameter, or None.
        This is the slope of the method-1 (ref) scaling: mf = coef0 * resp.
        Pass *when* to resolve the tank/fill in effect at that date rather
        than the current one -- see ref_tank_serial()."""
        serial = self.ref_tank_serial(when=when)
        if serial is None:
            return None
        coefs = self.scale_assignments(serial, pnum, run_date=when)
        if not coefs or coefs.get('coef0') is None:
            return None
        return float(coefs['coef0'])

    def ref_tank_unc_c0(self, pnum, when=None):
        """Reference-tank unc_c0 (uncertainty of the assigned coef0) for this
        parameter, or None. Pass *when* as in ref_tank_coef0()."""
        serial = self.ref_tank_serial(when=when)
        if serial is None:
            return None
        coefs = self.scale_assignments(serial, pnum, run_date=when)
        if not coefs or coefs.get('unc_c0') is None:
            return None
        return float(coefs['unc_c0'])

    def _week_air_filter(self, pnum, channel, week_start):
        """Return SQL fragments (where, t0, t1) selecting this analyte's air
        rows within the week [week_start, week_start+7d)."""
        t0 = pd.Timestamp(week_start).strftime('%Y-%m-%d')
        t1 = (pd.Timestamp(week_start) + pd.Timedelta(days=7)).strftime('%Y-%m-%d')
        air_in = ', '.join(str(p) for p in self.AIR_PORTS)
        channel_str = f"AND mf.channel = '{channel}'" if channel else ""
        where = (
            f"a.inst_num = {self.inst_num} "
            f"AND a.site_num = {self.site_num} "
            f"AND a.port IN ({air_in}) "
            f"AND mf.parameter_num = {pnum} "
            f"{channel_str} "
            f"AND a.analysis_time >= '{t0}' AND a.analysis_time < '{t1}'"
        )
        return where

    def get_week_mf_method(self, pnum, channel, week_start):
        """Return the recorded cal method (cal12/cal1/cal2) for this
        analyte/channel's air rows in the given week.

        Any value that is not a valid IE3 cal method (e.g. a legacy
        scale-simple 1, or NULL) is coerced to default_mf_method() so the GUI
        and batch always agree on a concrete cal method.
        """
        where = self._week_air_filter(pnum, channel, week_start)
        rows = self.db.doquery(f"""
            SELECT mf.mf_method_num AS m, COUNT(*) AS n
            FROM hats.ng_insitu_mole_fractions mf
            JOIN hats.ng_insitu_analysis a ON a.num = mf.analysis_num
            WHERE {where}
              AND mf.mf_method_num IS NOT NULL
            GROUP BY mf.mf_method_num
            ORDER BY n DESC
            LIMIT 1
        """)
        if rows:
            m = int(rows[0]['m'])
            if m in self.MF_METHOD_LABELS:
                return m
        return self.default_mf_method(pnum)

    def set_week_mf_method(self, pnum, channel, week_start, method_num):
        """Record the calibration method for this analyte/channel by writing
        mf_method_num on the air rows in the given week only. Returns nothing.
        """
        where = self._week_air_filter(pnum, channel, week_start)
        self.db.doquery(f"""
            UPDATE hats.ng_insitu_mole_fractions mf
            JOIN hats.ng_insitu_analysis a ON a.num = mf.analysis_num
            SET mf.mf_method_num = {int(method_num)}
            WHERE {where}
        """)

    def load_cal_week_data(self, pnum, channel, week_start, detrend=None):
        """Load cal+ref port data for the week starting on week_start.

        Returns same DataFrame structure as load_data() but limited to
        cal ports (1, 9) and ref port (5), covering [week_start, week_start+7d).
        detrend: a smoothing method (detrend_method_num) to use instead of the stored ones.
        """
        from datetime import timedelta as _td
        t0 = pd.Timestamp(week_start).strftime('%Y-%m-%d')
        t1 = (pd.Timestamp(week_start) + _td(days=7)).strftime('%Y-%m-%d')

        cal_ports = (self.CAL1_PORT, self.CAL2_PORT, self.STANDARD_PORT_NUM)
        port_in = ', '.join(str(p) for p in cal_ports)

        channel_str = f"AND channel = '{channel}'" if channel else ""

        query = f"""
            SELECT
                analysis_num,
                mf_num,
                analysis_time,
                run_time,
                site_num,
                inst_num,
                port,
                parameter_num,
                channel,
                ng_response_id,
                height,
                area,
                retention_time,
                mole_fraction,
                unc,
                rejected,
                sample_loop_temp,
                sample_loop_pressure,
                sample_loop_flow,
                detrend_method_num,
                mf_method_num
            FROM hats.ng_insitu_data_view
            WHERE inst_num = {self.inst_num}
              AND parameter_num = {pnum}
              {channel_str}
              AND site_num = {self.site_num}
              AND port IN ({port_in})
              AND (height IS NULL OR height <> -999)
              AND analysis_time BETWEEN '{t0}' AND '{t1}'
            ORDER BY analysis_time;
        """
        df = pd.DataFrame(self.db.doquery(query))
        if df.empty:
            return pd.DataFrame()

        df['analysis_time'] = pd.to_datetime(df['analysis_time'], errors='raise', utc=True)
        df['analysis_datetime'] = df['analysis_time']
        df['run_time'] = pd.to_datetime(df['run_time'], errors='raise', utc=True)
        df['parameter_num'] = df['parameter_num'].astype(int)
        df['run_type_num'] = 0
        df['height'] = df['height'].astype(float)
        df['area'] = df['area'].astype(float)
        df['retention_time'] = df['retention_time'].astype(float)
        df['rejected'] = df['rejected'].fillna(0).astype(int)
        df['detrend_method_num'] = df['detrend_method_num'].fillna(5).astype(int)
        if detrend is not None:                  # a smoothing method to try instead of the stored one
            df['detrend_method_num'] = int(detrend)
        df['mf_method_num'] = df['mf_method_num'].fillna(self.default_mf_method(pnum)).astype(int)
        df = self._apply_resp_corrections(df)
        df = self.norm.merge_smoothed_data(df)
        df = self.add_port_labels(df)
        return df.sort_values('analysis_datetime')

    def add_port_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add simple port labels and colors based on port number.

        Resolves each row's tank label as of its own analysis_datetime via
        tank_serials_for_dates() (the same date-aware lookup calc_mole_fraction
        uses), not a single "most recent" snapshot. self.port_config collapses
        ng_port_info to the latest row per port -- fine for "what's on this
        port right now", but wrong as a label for historical rows: once a
        port has a retirement 'Stop' row (see the CATS-SUM/NWR close-out
        pattern), it becomes the "latest" row for every date, so old merge-
        based logic would show every historical point as "Stop" too, even
        though the mole fractions (computed via the date-aware path) stay
        correct throughout.
        """
        df['port_idx'] = df['port'].astype(int)
        df['port_marker'] = 'o'

        tank_label = pd.Series(pd.NA, index=df.index, dtype='object')
        history = getattr(self, 'port_config_history', None)
        if history is not None and not history.empty:
            for port_num, group in df.groupby('port_idx'):
                tank_label.loc[group.index] = self.tank_serials_for_dates(
                    port_num, group['analysis_datetime']
                )

        port_str = df['port_idx'].astype(str)
        labeled = tank_label.astype(str) + ' (' + port_str + ')'
        df['port_label'] = labeled.where(tank_label.notna(), port_str)
        df['port_info'] = df['port_label']  # for compatibility with normalization and tooltips

        # Assign colors to ports using a colormap
        cmap = plt.get_cmap('tab20')
        ports = sorted(df['port'].dropna().unique())
        port_colors = {p: cmap(i % 20) for i, p in enumerate(ports)}
        df['port_color'] = df['port'].map(port_colors).fillna('gray')

        return df


class CATS_Instrument(IE3_Instrument):
    """CATS in-situ GC instrument.

    CATS has one instrument per site, each with its own inst_num (239-244).
    Data lives in the same ng_insitu_* tables as IE3.  Port layout:
      port 2 = cal1 (Std),  port 4 = air1,  port 6 = cal2 (Ref),  port 8 = air2.
    Mole fractions are computed by the inherited IE3_Instrument.calc_mole_fraction,
    which routes per-row on mf_method_num (ref / cal12 / cal1 / cal2) -- see
    cats_batch.py for the weekly-fit batch pipeline.
    """

    INST_NUM_BY_SITE: dict[str, int] = {
        'brw': 239,
        'sum': 240,
        'nwr': 241,
        'mlo': 242,
        'smo': 243,
        'spo': 244,
    }

    # These are processing-view filters, not ng_insitu_analysis run-type IDs.
    # The GUI maps Air Samples to monthly chunks and Calibrations to weekly
    # ng_response fit dates for the selected analyte/channel.
    RUN_TYPE_MAP = {
        "All": None,
        "Air Samples": "air",
        "Calibrations": "cal",
    }
    DEFAULT_ANALYTE_NAME = "N2O"
    DEFAULT_ANALYTE_CHANNEL = "q"

    # cal2 (Ref tank, port 6) is both the normalization reference and CAL2.
    STANDARD_PORT_NUM = 6
    CAL1_PORT = 2
    CAL2_PORT = 6
    AIR_PORTS = [4, 8]
    # Exclude cal tank ports from air-only autoscale; keep air ports 4 & 8.
    EXCLUDE = [2, 6]
    AUTOSCALE_STANDARD_PORTS = [2, 6]
    # CATS keeps its full multi-decade record (no pre-production test window).
    DATA_START_DATE = None

    def __init__(self, site: str = "brw"):
        site = site.lower()
        if site not in self.INST_NUM_BY_SITE:
            raise ValueError(
                f"Invalid CATS site {site!r}. Valid: {sorted(self.INST_NUM_BY_SITE)}"
            )

        # Bootstrap HATS_DB_Functions (sets up DB connection, inst_id, inst_num=239).
        # Then immediately override inst_num for the actual site.
        HATS_DB_Functions.__init__(self, 'cats')
        self.inst_num = self.INST_NUM_BY_SITE[site]

        self.site = site
        self.site_num = self._site_num_for(site)
        self.start_date = '19980101'
        self.gc_dir = Path(f"/hats/gc/{site}")
        self.export_dir = Path("/hats/gc/cats_results")
        self.response_type = 'height'

        self.molecules = self.query_molecules()
        analyte_rows = self.db.doquery(
            "SELECT display_name, param_num, channel, disp_order "
            f"FROM hats.analyte_list WHERE inst_num = {self.inst_num};"
        ) or []
        df_analytes = pd.DataFrame(analyte_rows)
        if not df_analytes.empty:
            df_analytes['channel'] = (
                df_analytes['channel'].fillna('').astype(str).str.lower().str.strip()
            )
            df_analytes['disp_order'] = pd.to_numeric(df_analytes['disp_order'], errors='coerce')
            df_analytes = df_analytes.sort_values(
                ['disp_order', 'channel', 'display_name'], na_position='last'
            )
            df_analytes['display_name_ch'] = df_analytes.apply(
                lambda r: f"{r['display_name']} ({r['channel']})" if r['channel'] else r['display_name'],
                axis=1,
            )
            self.analytes = dict(zip(df_analytes['display_name_ch'], df_analytes['param_num']))
        else:
            self.analytes = {}

        # Preferred-channel history is read-only UI/query metadata. Processing
        # selectors retain only real analyte/channel pairs.
        self.preferred_channel_history = self.return_preferred_channel()

        self.analytes_inv = {int(v): k for k, v in self.analytes.items()}
        self.analytes_inv[None] = self.DEFAULT_ANALYTE_NAME

        self.port_config = self._load_port_config()
        self.norm = Normalizing(self.inst_id, self.STANDARD_PORT_NUM, 'port', self.response_type)
        # scale_assignment_history() cache -- see that method's docstring.
        self._scale_assignment_cache: dict = {}
        # Manual mole-fraction corrections -- see _load_mf_offsets()'s docstring.
        self.mf_offsets = self._load_mf_offsets()

    def _site_num_for(self, site: str) -> int:
        rows = self.db.doquery(
            f"SELECT num FROM gmd.site WHERE lower(code) = '{site}';"
        )
        return int(rows[0]['num'])

    def get_valid_sites(self) -> dict:
        codes = ",".join(f"'{s.upper()}'" for s in self.INST_NUM_BY_SITE)
        sql = f"SELECT num, code FROM gmd.site WHERE code IN ({codes});"
        df = pd.DataFrame(self.db.doquery(sql))
        if df.empty:
            return {}
        return dict(zip(df['code'].str.lower(), df['num']))

    def _null_mole_fraction_for_zero_height(self, df):
        """CATS-only guard: force mole_fraction/unc to NaN for any row with
        height==0, an extreme normalized_resp outlier, OR whose computed
        mole_fraction came out non-finite (inf/-inf), regardless of what the
        raw calculation produced.

        height==0 means no peak was integrated at all -- not a real
        measurement -- so that row's own mole_fraction is nulled directly.
        But height==0 on a REFERENCE port injection also corrupts
        normalized_resp for OTHER rows normalized against it (dividing by a
        near-zero interpolated reference response), producing inf/-inf mole
        fractions on rows whose own height is perfectly fine -- a per-row
        height==0 check alone can't catch that cross-contamination, so any
        row whose mole_fraction comes out non-finite is nulled too,
        regardless of which row's height actually caused it. Confirmed for
        an ~11-day BRW SF6 reference-tank dropout in 2007: 7 air rows had
        height==0 directly, but 98 more had inf/-inf mole_fraction from
        normalizing against that corrupted reference -- silently poisoning
        a downstream median-based statistic with -inf rather than just
        being absent data.

        merge_smoothed_data()'s max_ref_gap_multiplier only rejects a
        reference gap by TIME (nearest valid reference too far away in
        clock time); it doesn't catch a reference that's *recovering* from
        an outage and produces real, nonzero, but still-abnormally-low
        readings right at the edge of the gap -- close enough in time to
        pass the gap check, but far too small in magnitude to be a valid
        baseline. Confirmed for NWR SF6 (q), 2005-05: an 18-day cal2
        (port 6) height==0 dropout resolved into several hours of
        still-ramping-up low readings (34-57 vs a normal ~150-190 there),
        which the gap check accepted as "close enough" and produced finite
        but absurd mole fractions up to ~6900 ppt (vs a ~5.5 ppt baseline).
        normalized_resp is dimensionless and self-calibrating around ~1
        (air and reference are always within a similar concentration range
        by network design), so a robust (median/MAD) outlier check on it
        catches this magnitude-based corruption without needing a
        per-species ppt threshold -- real single-injection noise/pollution
        events sit within roughly +-25% of the median in this data; the
        confirmed corrupted rows were 30-1900x away. Skipped below min_n
        (needs enough points for a stable MAD; a handful of legitimately
        noisy rows shouldn't get flagged as their own outliers).

        Called from every CATS mole-fraction computation path (this class's
        calc_mole_fraction/calc_mole_fraction_scale_simple and
        CATS_batch.calc_mole_fraction_from_fits) so the guard applies
        regardless of which method/fit path a row goes through. IE3 keeps
        the base, unguarded behavior -- this is CATS-specific by design,
        not a shared IE3_Instrument change.
        """
        if df.empty or 'mole_fraction' not in df.columns:
            return df
        mf = pd.to_numeric(df['mole_fraction'], errors='coerce')
        invalid = ~np.isfinite(mf) & mf.notna()  # inf/-inf only; leave real NaN alone
        if 'height' in df.columns:
            invalid = invalid | pd.to_numeric(df['height'], errors='coerce').eq(0)
        if 'normalized_resp' in df.columns:
            min_n = 20
            outlier_k = 20  # multiples of robust sigma; see docstring
            nr = pd.to_numeric(df['normalized_resp'], errors='coerce')
            valid_nr = nr[nr.notna() & (nr > 0)]
            if len(valid_nr) >= min_n:
                med = valid_nr.median()
                mad = (valid_nr - med).abs().median()
                if mad > 0:
                    robust_sigma = 1.4826 * mad
                    outlier = (nr - med).abs() > (outlier_k * robust_sigma)
                    invalid = invalid | outlier.fillna(False)
        if invalid.any():
            df = df.copy()
            df.loc[invalid, 'mole_fraction'] = np.nan
            if 'unc' in df.columns:
                df.loc[invalid, 'unc'] = np.nan
        return df

    def calc_mole_fraction(self, df, fits=None):
        """CATS override of the base per-method dispatch: apply the
        zero-height guard (see _null_mole_fraction_for_zero_height) after
        the base class routes each row through scale_simple/cal_fit.
        fits: see IE3_Instrument.calc_mole_fraction."""
        return self._null_mole_fraction_for_zero_height(super().calc_mole_fraction(df, fits=fits))

    def calc_mole_fraction_scale_simple(self, df):
        """Scale CATS rows with the reference tank installed at each analysis."""
        if df.empty:
            out = df.copy()
            out['mole_fraction'] = pd.Series(dtype='float64')
            return out

        out = df.copy()
        out['mole_fraction'] = np.nan
        pnum = int(out['parameter_num'].iat[0])
        date_col = next(
            (col for col in ('analysis_datetime', 'analysis_time', 'run_time')
             if col in out.columns),
            None,
        )
        if date_col is None:
            return out

        dates = pd.to_datetime(out[date_col], errors='coerce', utc=True)
        serials = self.tank_serials_for_dates(self.STANDARD_PORT_NUM, dates)
        normalized = pd.to_numeric(out['normalized_resp'], errors='coerce')
        for serial in serials.dropna().unique():
            mask = serials.eq(serial)
            coef0 = self.scale_assignment_values_for_dates(
                serial, pnum, dates.loc[mask], key='coef0'
            )
            out.loc[mask, 'mole_fraction'] = normalized.loc[mask] * coef0
        return self._null_mole_fraction_for_zero_height(out)


class BLD1_Instrument(HATS_DB_Functions):
    """ Class for accessing BLD1 (Stratcore) specific functions in the HATS database. """
    
    RUN_TYPE_MAP = {
        # Name: run_type_num
        "All": None,        # no filter
        "Calibrations": 2,
        "Other": 4,
        "Zero": 6,
        "Test": 10,
        "Aircore": 9,
    }
    STANDARD_PORT_NUM = 11       # port number the standard is run on.
    CAL_RUN_TYPES = {2}         # run_type_num values written to hats.calibrations
    WARMUP_RUN_TYPE = 3         # run type num warmup runs are on.
    EXCLUDE = []               # exclude from autoscaling
    BASE_MARKER_SIZE = 15

    MARKER_MAP = {
        1: 'o',    # Standard
        11: 'D',   # aircore
        12: '*',   # Cal
        13: 'o',
        14: 'o',
        15: 'o',
        16: 'o',
        17: 'o',
        18: 'o',
        19: 'o',
    }
    
    COLOR_MAP = {1: 'cornflowerblue', 11: 'orange', 12: 'darkgreen', 13: 'cyan', 14: 'pink',
                 15: 'gray', 16: 'blue', 17: 'red', 18: 'darkred', 19: 'lightgreen',
                 3: 'orange', 5: 'gray', 7: 'red'}  # ports used in 2021
    
    def __init__(self):
        super().__init__()
        self.inst_id = 'bld1'
        self.inst_num = self.INSTRUMENTS.get(self.inst_id)  # Lookup inst_num from INSTRUMENTS
        self.start_date = '20210906'         # data before this date is not used.
        self.gc_dir = Path("/hats/gc/bld1")
        self.export_dir = self.gc_dir / "results"
        self.response_type = 'height'

        self.analytes = {'SF6':6, 'N2O':5, 'CFC11':114, 'CFC12':22, 'CFC113':32, 'h1211':26}
        self.gas_chans = {
            'a': ['CFC11', 'CFC12', 'CFC113', 'h1211'],
            'b': ['SF6', 'N2O']
        }
        self.chan_map = {gas: ch for ch, gases in self.gas_chans.items() for gas in gases}

        self.molecules  = self.analytes.keys()
        self.analytes_inv = {v: k for k, v in self.analytes.items()}

        self.norm = Normalizing(self.inst_id, self.STANDARD_PORT_NUM, 'port', self.response_type)

    def load_data(self, pnum, channel=None, run_type_num=None, start_date=None, end_date=None, verbose=True):
        """Load data from the database with date filtering.
        Args:
            pnum (int): Parameter number to filter data.
            channel (str, optional): Channel to filter data. Defaults to None.
            run_type_num (int, optional): Run type number to filter data. Defaults to None.
            start_date (str, optional): Start date in YYMM format. Defaults to None.
            end_date (str, optional): End date in YYMM format. Defaults to None.
        """
        t0 = time.time()
        
        if end_date is None:
            # run_time is stored in UTC; local today() would drop the last
            # ~6-7 hours of runs from the default window.
            end_date = datetime.now(timezone.utc).replace(tzinfo=None)
        elif len(end_date) == 4:
            # check for YYMM format
            end_date = datetime.strptime(end_date, "%y%m")
            end_date = (end_date + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d 23:59:59")    # end of the month
        else:
            # expecting '%Y-%m-%d %H:%M:%s' format
            pass

        if start_date is None:
            start_date = end_date - timedelta(days=30)
        elif len(start_date) == 4: 
            # check for YYMM format
            start_date = datetime.strptime(start_date, "%y%m")
            start_date = start_date.strftime("%Y-%m-01")    # beginning of the month
        else:
            # expecting '%Y-%m-%d %H:%M:%s' format
            pass
       
        # select run type filter (always exclude warmup runs if no filter specified)
        if run_type_num is not None:
            run_type_filter = f"AND run_type_num = {run_type_num}"
        else:
            run_type_filter = f"AND run_type_num != {self.WARMUP_RUN_TYPE}"
            
        channel_str = f"AND channel = '{channel}'" if channel else ""

        if verbose:
            print(f"Loading data from {start_date} to {end_date} for parameter {pnum}")

        query = f"""
            SELECT * FROM hats.ng_data_processing_view
            WHERE inst_num = {self.inst_num}
                AND parameter_num = {pnum}
                {channel_str}
                {run_type_filter}
                AND (height IS NULL OR height <> -999)
                #AND detrend_method_num != 3
                AND run_time BETWEEN '{start_date}' AND '{end_date}'
            ORDER BY analysis_datetime;
        """
        df = pd.DataFrame(self.db.doquery(query))
        if df.empty:
            if verbose:
                print(f"No data found for parameter {pnum} in the specified date range.")
            return pd.DataFrame()
        
        #print(f"Data loaded in {time.time()-t0:.4f}s, {len(df)} rows.")
        
        df['analysis_datetime'] = pd.to_datetime(df['analysis_datetime'], errors='raise', utc=True)
        df['run_time']          = pd.to_datetime(df['run_time'], errors='raise', utc=True)
        df['run_type_num']      = df['run_type_num'].astype(int)
        df['detrend_method_num'] = df['detrend_method_num'].astype(int)
        df['height']            = df['height'].astype(float)
        df = self.norm.merge_smoothed_data(df)
        
        # only set scale_num if first row is null
        if df['cal_scale_num'].isna().iat[0]:
            df['cal_scale_num'] = self.qurey_return_scale_num(pnum)

        if 'rejected' in df.columns:
            df['rejected'] = df['rejected'].fillna(0).astype(int)
        else:
            df['rejected'] = 0
        df.drop(columns=['data_flag'], errors='ignore', inplace=True)
        
        df = self.add_port_labels(df)   # port labels, colors, and markers (port_idx)

        return df.sort_values('analysis_datetime')
    
    def add_port_labels(self, df):
        """ Helper function to add port labels to the dataframe. """
        # base port label on port_info and port number
        df['port_label'] = (
            df['port_info'].fillna('unknown').str.strip() + ' (' +
            df['port'].astype(int).astype(str) + ')'
        )

        # clean up any stray spaces
        df['port_label'] = (
            df['port_label']
            .str.replace(r'\s+', ' ', regex=True)
            .str.strip()
        )
        
        df['port_label'] = (
            df['port_label']
            .str.replace('0-0 (0)', '')
            .str.strip()
        )

        # base port_idx logic for both
        df['port_idx'] = df['port'].astype(int)

        # Start with site-based colors
        df['port_color'] = df['port'].map(self.COLOR_MAP).fillna('gray')

        # port markers
        df['port_marker'] = df['port_idx'].map(self.MARKER_MAP)

        return df

    def load_calcurves(self, pnum, channel, earliest_run):
        """
        Returns the calibration curves from ng_response for a given parameter number and channel,
        from 60 days before to 7 days after the selected run (as FE3). BLD1 cal runs are usually
        the day before the AirCore runs, so the window must reach back.
        """
        scale_num = self.qurey_return_scale_num(pnum)
        
        ch = ''
        if channel is not None:
            ch = f"and channel = '{channel}'"
        
        sql = f"""
            SELECT id, run_date, serial_number, coef0, coef1, coef2, coef3, function, flag FROM hats.ng_response
                where inst_num = {self.inst_num}
                and scale_num = {scale_num}
                {ch}
                and run_date BETWEEN DATE_SUB('{earliest_run}', INTERVAL 60 DAY) AND DATE_ADD('{earliest_run}', INTERVAL 7 DAY)
            order by run_date desc;
        """
        df = pd.DataFrame(self.db.doquery(sql))
        if df.empty:
            print(f"No calibration curves found for parameter {pnum} and channel '{channel}'.")
            return df
        df['flag'] = pd.to_numeric(df['flag'], errors='coerce').fillna(1).astype(int)
        return df
    
    def export_run(self, df, file):
        pass
                
    def export_run_alldata(self, df, file):
        
        start_date = df['run_time'].min().strftime('%Y-%m-%d %H:%M:%S')

        query = f"""
            SELECT analysis_datetime, run_time, port, port_info, parameter_num,
               height, mole_fraction, retention_time, flag FROM hats.ng_data_view
            WHERE inst_num = {self.inst_num}
                AND run_time = '{start_date}'
            ORDER BY analysis_datetime;
        """

        df = pd.DataFrame(self.db.doquery(query))

        # --- Map flag strings to boolean ---
        if 'flag' in df.columns:
            df['flag'] = df['flag'].apply(lambda x: False if str(x).strip() == '...' else True)

        self.export_run_legacy(df, file)

    def export_run_legacy(self, df, filepath):
        """
        Export the current run to a legacy CSV format, flattening analytes
        (SF6, N2O, CFC11, CFC12, CFC113, h1211) into columns based on parameter_num.
        Ensures one row per analysis_datetime.
        """

        #analytes = ['SF6', 'N2O', 'CFC11', 'CFC12', 'CFC113', 'h1211']
        analytes = self.analytes.keys()
        base_cols = ['time', 'port']  # <-- 'time' instead of 'analysis_time'
        export_cols = base_cols + [
            f"{mol}_{suffix}"
            for mol in analytes
            for suffix in ['ht', 'rt', 'value', 'flag']
        ]

        # --- Base table: one row per unique timestamp ---
        df_base = (
            df[['analysis_datetime', 'port']]
            .drop_duplicates(subset=['analysis_datetime'])
            .copy()
        )
        df_base['time'] = pd.to_datetime(df_base['analysis_datetime']).dt.strftime('%Y-%m-%d %H:%M:%S')
        df_out = df_base[['time', 'port']].copy()

        # --- Add analyte data (pivot per analyte then merge) ---
        for mol, pnum in self.analytes.items():
            subset = df[df['parameter_num'] == pnum].copy()

            # ensure expected columns
            for col in ['height', 'retention_time', 'mole_fraction', 'flag']:
                if col not in subset.columns:
                    subset[col] = pd.NA if col != 'flag' else False

            # rename for clarity
            subset.rename(columns={
                'height': f'{mol}_ht',
                'retention_time': f'{mol}_rt',
                'mole_fraction': f'{mol}_value',
                'flag': f'{mol}_flag'
            }, inplace=True)

            # ensure datetime column for merge
            subset['analysis_dt'] = pd.to_datetime(subset['analysis_datetime'])
            df_out['analysis_dt'] = pd.to_datetime(df_out['time'])

            # reduce to one row per analysis_datetime
            subset = subset.groupby('analysis_dt', as_index=False).first()

            # merge safely
            df_out = df_out.merge(
                subset[['analysis_dt', f'{mol}_ht', f'{mol}_rt', f'{mol}_value', f'{mol}_flag']],
                on='analysis_dt',
                how='left'
            )

        # drop helper column
        df_out.drop(columns=['analysis_dt'], inplace=True, errors='ignore')

        # --- Ensure all expected columns exist ---
        for col in export_cols:
            if col not in df_out.columns:
                df_out[col] = False if col.endswith('_flag') else pd.NA

        # --- Reorder columns and save ---
        df_out = df_out[export_cols]
        df_out.to_csv(filepath, index=False)
        print(f"Legacy CSV saved: {filepath}")
