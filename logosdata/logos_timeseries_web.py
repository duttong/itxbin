"""The logos_data Timeseries tab for the web page (omi hats/logos_data.php?view=ts), without Qt.

TimeseriesWidget (logos_timeseries.py) keeps its queries and dataset rules on
the widget, reading the analyte, years and sites from its Qt controls.
HeadlessTimeseries stands in for the widget: plain values take the controls'
place and every other attribute is borrowed from TimeseriesWidget, so the web
page plots exactly what the desktop figure does, from the same SQL.

logos_data_service.py calls the op_* functions here:

    {"op": "tsinit", "inst": "m4"}       analytes, sites (by latitude, with colours), datasets, exports
    {"op": "ts", "inst": "m4", "analyte": "CFC-11", "start": 2022, "end": 2026, "means": false}
                                         every dataset for every site, flagged rows included (marked); the flask
                                         10-day and monthly means only with "means" (they are off by default)
    {"op": "tsmeans", ...as ts...}       just those means (and FE3's OTTO ones), when one is ticked
    {"op": "tstags", "inst": "m4", "mf_nums": [..]}            the tags on those mole fractions
    {"op": "tstag", "inst": "m4", "mf_nums": [..], "tag": 141, "apply": true}    (rw/admin)
    {"op": "tscomment", "inst": "m4", "mf_nums": [..], "comment": "text"}        (rw/admin)
    {"op": "tsrelstd", "inst": "m4", "analyte": "CFC-11", "start": 2022, "end": 2026}
                                         the Relative Stddev figure's flask means (flask runs, unrejected)
    {"op": "tspreview", "inst": "m4", "kind": "mstar_sel", ...as tsexport, no all_analytes}
                                         what that export would write, as the desktop's Plot button shows it
    {"op": "tsexport", "inst": "m4", "kind": "mstar_sel", "analyte": "CFC-11", "start": 2022, "end": 2026,
     "sites": [..], "all_analytes": false}    -> {"name": file name, "b64": contents (a .zip for several files)}

Tagging from the time series only writes tags, as on the desktop: mole
fractions and means follow at the next batch run.

BLD1 (bld1_timeseries) and PRS (prs_timeseries, read only) have their own
datasets, built here: the desktop has no PRS Timeseries tab.
"""

import base64
import io
import os
import re
import tempfile
import time
import types
import zipfile

import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

import logos_timeseries as lts
from data_export import MstarDataExporter, MstarMonthlyExporter, MstarGlobalMeansExporter, FecdDataExporter

PALETTES = ('Latitude', 'tab10', 'Dark2')


class _Value:
    """A spin box's value()."""
    def __init__(self, v):
        self._v = int(v)

    def value(self):
        return self._v


class _Combo:
    """The analyte combo's currentText() (and the setters the widget calls on it)."""
    def __init__(self, text):
        self.text = text

    def currentText(self):
        return self.text

    def findText(self, text, *a):
        return 0

    def setCurrentIndex(self, i):
        pass


class _Check:
    """A site check box."""
    def __init__(self, site, on):
        self._site, self._on = site, on

    def text(self):
        return self._site

    def isChecked(self):
        return self._on


class HeadlessTimeseries:
    """TimeseriesWidget's query and dataset code with plain values for its controls."""

    def __init__(self, instrument, analyte=None, start=None, end=None, sites=None):
        self.instrument = instrument
        self._cached_df = None
        self._last_query_params = None
        self._cached_insitu_df = None
        self._last_insitu_params = None
        inst_analytes = instrument.analytes or {}
        # As TimeseriesWidget.__init__: IE3/CATS show one date-aware preferred stream per compound.
        self.force_preferred_channel = instrument.inst_id in ('cats', 'ie3')
        if self.force_preferred_channel:
            self.analytes = {}
            for name, pnum in inst_analytes.items():
                self.analytes.setdefault(re.sub(r'\s+\([^()]+\)\s*$', '', name), pnum)
        else:
            self.analytes = dict(inst_analytes)
        try:
            info = self.get_site_info().sort_values('lat', ascending=False)
            self.sites_by_lat = info['code'].tolist()
            self.site_lat_map = {c: float(l) for c, l in zip(info['code'], info['lat'])}
        except Exception:
            self.sites_by_lat = sorted(lts.LOGOS_sites)
            self.site_lat_map = {}
        self.current_analyte = analyte or (next(iter(self.analytes)) if self.analytes else None)
        self.current_channel = lts._explicit_channel(self.current_analyte)
        self.analyte_combo = _Combo(self.current_analyte)
        self.start_year = _Value(start or 2000)
        self.end_year = _Value(end or pd.Timestamp.now().year)
        on = set(self.sites_by_lat if sites is None else sites)
        self.site_checks = [_Check(s, s in on) for s in self.sites_by_lat]

    def set_current_analyte(self, analyte_name):
        self.current_analyte = analyte_name or None
        self.current_channel = lts._explicit_channel(analyte_name) if analyte_name else None
        self.analyte_combo.text = analyte_name

    def __getattr__(self, name):
        # Everything else is the widget's own: its methods bound to this object, its class attributes as they are.
        try:
            attr = getattr(lts.TimeseriesWidget, name)
        except AttributeError:
            raise AttributeError(name) from None
        if isinstance(attr, types.FunctionType):
            return types.MethodType(attr, self)
        return attr


def _hex(c):
    return mcolors.to_hex(c, keep_alpha=False)


def site_colours(sites):
    return {p: {s: _hex(c) for s, c in lts.build_site_colors(sites, p).items()} for p in PALETTES}


def _ts(v):
    """Timestamps as the page's strings (UTC, to the second)."""
    s = pd.to_datetime(pd.Series(v))
    return s.dt.strftime('%Y-%m-%d %H:%M:%S').astype(object).where(s.notna(), None).tolist()     # vectorized: a loop took 0.3 s on 15k


def _num(v, digits=6):
    a = pd.to_numeric(pd.Series(v), errors='coerce').to_numpy(dtype=float)
    return [None if not np.isfinite(x) else round(float(x), digits) for x in a]


def _ints(v):
    a = pd.to_numeric(pd.Series(v), errors='coerce')
    return [None if pd.isna(x) else int(x) for x in a]


def _strs(v):
    return [None if (x is None or (isinstance(x, float) and np.isnan(x))) else str(x) for x in v]


def _means(df, x, mean, std, extra=None):
    """A binned or averaged dataset: {site, t, y, sd} columns, rows with no mean dropped."""
    if df is None or df.empty:
        return None
    m = pd.to_numeric(df[mean], errors='coerce')
    df = df[np.isfinite(m)]
    if df.empty:
        return None
    out = {'site': _strs(df['site']), 't': _ts(df[x]), 'y': _num(df[mean]), 'sd': _num(df[std])}
    for k, col in (extra or {}).items():
        out[k] = _ints(df[col]) if col == 'port' else _strs(df[col])
    return out


def _insitu_binned(ts, insitu, period):
    """Per (port, site, bin) mean and spread of the unflagged in situ air data; bins of one value are dropped (as the desktop)."""
    if insitu.empty:
        return None
    clean = insitu[insitu['rejected'] == 0].copy()
    if clean.empty:
        return None
    clean['_period'] = period.loc[clean.index]
    agg = clean.groupby(['port', 'site', '_period'])['mole_fraction'].agg(['mean', 'std', 'count']).reset_index()
    agg = agg[(agg['count'] >= 2) & np.isfinite(agg['std'])]
    return _means(agg, '_period', 'mean', 'std', {'port': 'port'})


def _merge(a, b):
    if not a:
        return b
    if not b:
        return a
    return {k: a.get(k, [None] * len(a['t'])) + b.get(k, [None] * len(b['t'])) for k in set(a) | set(b)}


def _bins(df, x, value):
    """10-day (days 1-10, 11-20, 21 on) and monthly mean and spread of a column, per site, as the desktop's SQL
    computes them (AVG and STDDEV, which is the population s.d.)."""
    d = df.dropna(subset=[value]).copy()
    if d.empty:
        return None, None
    t = pd.to_datetime(d[x])
    month = t.dt.to_period('M').dt.to_timestamp()
    day = t.dt.day
    d['_month'] = month
    d['_tenday'] = month + pd.to_timedelta(np.where(day <= 10, 0, np.where(day <= 20, 10, 20)), unit='D')
    out = []
    for col in ('_tenday', '_month'):
        g = d.groupby(['site', col])[value].agg(mean='mean', std=lambda v: float(np.std(v.to_numpy(dtype=float)))).reset_index()
        out.append(_means(g.sort_values(['site', col]), col, 'mean', 'std'))
    return out[0], out[1]


def flask_means(ts, analyte):
    """The flask 10-day and monthly means of query_10day_mean_data() and query_monthly_mean_data() from one read of
    the pair means instead of two (same source, filters and site labels: M4 pools the M-system and splits out the PFP
    pseudo-sites).  None, None for in situ instruments, whose means come from their own air data."""
    inst = ts.instrument
    if inst.inst_id in ('ie3', 'cats'):
        return None, None
    pnum = ts._resolve_pnum(analyte)
    if pnum is None:
        return None, None
    channel, use_pref = ts._channel_selection(analyte)
    ch_filter = (ts._preferred_channel_filter_sql('v.channel', 'v.parameter_num', 'v.sample_datetime') if use_pref
                 else (f"AND v.channel = '{channel}'" if channel else ''))
    active = ts.get_active_sites()
    site_label, sites = ts._pair_avg_site_sql(active)
    if not sites:
        return None, None
    inst_sql, inst_params = ts._binned_inst_filter()
    sql = f"""
        SELECT {site_label} AS site, v.sample_datetime, v.pair_avg
        FROM {ts._pair_avg_source()} v
        WHERE {inst_sql} AND v.parameter_num = %s {ch_filter}
          AND {lts.not_test_pair('v.pair_id_num')}
          AND UPPER(v.site) IN ({",".join(["%s"] * len(sites))})
          AND YEAR(v.sample_datetime) BETWEEN %s AND %s
    """
    df = pd.DataFrame(inst.doquery(sql, inst_params + [pnum] + sites + [ts.start_year.value(), ts.end_year.value()]))
    if df.empty:
        return None, None
    df = df[df['site'].isin(active)]
    df['pair_avg'] = pd.to_numeric(df['pair_avg'], errors='coerce')
    return _bins(df, 'sample_datetime', 'pair_avg')


def otto_means(ts, analyte):
    """FE3's OTTO 10-day and monthly means (query_otto_10day/monthly_mean_data) from one read."""
    if ts.instrument.inst_num != 193:
        return None, None
    pnum = ts._resolve_pnum(analyte)
    sites = [s for s in ts.get_active_sites() if s not in lts.PFP_SITES]
    if pnum is None or not sites:
        return None, None
    df = pd.DataFrame(ts.instrument.doquery(f"""
        SELECT UPPER(site) AS site, sample_datetime, pair_avg FROM hats.ng_pair_avg_view
        WHERE inst_id = 'OTTO' AND parameter_num = %s AND UPPER(site) IN ({",".join(["%s"] * len(sites))})
          AND YEAR(sample_datetime) BETWEEN %s AND %s""", [pnum] + sites + [ts.start_year.value(), ts.end_year.value()]))
    if df.empty:
        return None, None
    df['pair_avg'] = pd.to_numeric(df['pair_avg'], errors='coerce')
    return _bins(df, 'sample_datetime', 'pair_avg')


def means(inst, analyte, start, end, ts=None):
    """The datasets that are off by default and cost a read of every pair mean: flask (and OTTO) 10-day and monthly."""
    if inst.inst_num == BLD1_INST_NUM:       # BLD1: the surface means are fECD's (FE3 + OTTO) for the same compound
        fe3, name = surface_for(analyte)
        return means(fe3, name, start, end)
    if inst.inst_id == PRS_INST_ID:          # PRS: binned from its own sample rows
        tenday, monthly = prs_means(prs_samples(inst, analyte, start, end))
        return {k: v for k, v in {'tenday': tenday, 'monthly': monthly}.items() if v}
    ts = ts or HeadlessTimeseries(inst, analyte, start, end)
    tenday, monthly = flask_means(ts, analyte)
    otto10, ottomon = otto_means(ts, analyte)
    return {k: v for k, v in {'tenday': tenday, 'monthly': monthly, 'otto10': otto10, 'ottomon': ottomon}.items() if v}


_MSTAR_LAST = [0.0, None]       # (when read, last year with an M1/M3 analysis)


def mstar_last_year(inst):
    """The last year M1 or M3 analysed a flask (their samples are all before it); read at most once a day."""
    if time.time() - _MSTAR_LAST[0] > 86400 or _MSTAR_LAST[1] is None:
        rows = inst.doquery('SELECT YEAR(MAX(analysis_time)) y FROM hats.ng_analysis WHERE inst_num IN (46, 54)') or []
        _MSTAR_LAST[:] = [time.time(), int(rows[0]['y']) if rows and rows[0]['y'] is not None else 9999]
    return _MSTAR_LAST[1]


def timeseries(inst, analyte, start, end, with_means=True):
    """Every dataset of the desktop Timeseries figure for one analyte and year range, for all of the instrument's sites.
    The page filters by site and by flag, so those toggles need no new request."""
    if inst.inst_num == BLD1_INST_NUM:
        return bld1_timeseries(inst, analyte, start, end, with_means)
    if inst.inst_id == PRS_INST_ID:
        return prs_timeseries(inst, analyte, start, end)
    ts = HeadlessTimeseries(inst, analyte, start, end)
    if analyte not in ts.analytes and ts._resolve_pnum(analyte) is None:
        raise ValueError(f'unknown analyte {analyte!r}')
    is_m4, is_fe3 = inst.inst_num == 192, inst.inst_num == 193
    out = {'analyte': analyte, 'start': int(start), 'end': int(end), 'sets': {}}
    sets = out['sets']

    df = ts.query_flask_data(force=True, analyte=analyte)
    if not df.empty:
        sets['samples'] = {
            't': _ts(df['sample_datetime']), 'y': _num(df['mole_fraction']), 'site': _strs(df['site']),
            'rej': _ints(df['rejected'].fillna(0)), 'mf': _ints(df['ng_mole_fraction_num']),
            'run': _ts(df['run_time']), 'at': _ts(df['analysis_datetime']), 'rt': _ints(df['run_type_num']),
            'sid': _strs(df['sample_id']), 'pair': _ints(df['pair_id_num']), 'ch': _strs(df['channel']),
        }
    ds = ts.build_datasets(df, show_flagged=True)
    fm = ds.get('Flask mean', pd.DataFrame())
    mstar = is_m4 and int(start) <= mstar_last_year(inst)       # M1/M3 ended in 2023: no read for later years
    if mstar:
        mfm = ts.query_mstar_flask_data(analyte)       # M1/M3 store flask means: they join "Flask mean"
        if not mfm.empty:
            fm = pd.concat([d for d in (fm, mfm) if not d.empty], ignore_index=True)
    sets['flask'] = _means(fm, 'sample_datetime', 'mean', 'std', {'sid': 'sample_id'})
    sets['pair'] = _means(ds.get('Pair mean', pd.DataFrame()), 'sample_datetime', 'mean', 'std', {'pair': 'pair_id_num'})

    if mstar:      # M1/M3 pair means: the pre-2022 half of "All samples", with the mole fractions behind each
        mp = ts.query_mstar_pair_data(analyte, include_tagged=True)
        if not mp.empty:
            sets['mstar'] = {
                't': _ts(mp['sample_datetime']), 'y': _num(mp['pair_avg']), 'site': _strs(mp['site']),
                'rej': _ints(mp['rejected'].fillna(0)), 'pair': _ints(mp['pair_id_num']),
                'flasks': [list(x) for x in mp['flask_ids']], 'mfs': [list(x) for x in mp['mf_nums']],
            }

    insitu = ts.query_insitu_data(analyte, force=True)
    if not insitu.empty:
        ports = list(getattr(inst, 'AIR_PORTS', [3, 7]))
        sets['insitu'] = {
            't': _ts(insitu['analysis_time']), 'y': _num(insitu['mole_fraction']), 'site': _strs(insitu['site']),
            'rej': _ints(insitu['rejected']), 'mf': _ints(insitu['mf_num']), 'port': _ints(insitu['port']),
            'run': _ts(insitu['run_time']), 'ch': _strs(insitu['channel']),
        }
        out['air_ports'] = ports
        month = insitu['analysis_time'].dt.to_period('M').dt.to_timestamp()
        day = insitu['analysis_time'].dt.day
        tenday = month + pd.to_timedelta(np.where(day <= 10, 0, np.where(day <= 20, 10, 20)), unit='D')
        sets['tenday'] = _insitu_binned(ts, insitu, tenday)
        sets['monthly'] = _insitu_binned(ts, insitu, month)

    if with_means:
        m = means(inst, analyte, start, end, ts)
        for k in ('tenday', 'monthly'):
            sets[k] = _merge(m.get(k), sets.get(k))
        for k in ('otto10', 'ottomon'):
            sets[k] = m.get(k)
    out['means'] = bool(with_means)

    if is_fe3:
        op = ts.query_otto_pair_data(analyte)
        if not op.empty:
            sets['otto'] = {'t': _ts(op['sample_datetime']), 'y': _num(op['pair_avg']), 'site': _strs(op['site']),
                            'sd': _num(op['pair_stdv'])}

    out['sets'] = {k: v for k, v in sets.items() if v}
    return out


# ── BLD1: AirCore profiles from Boulder, with fECD surface data ──
# BLD1 analyses AirCore samples: a flight's core is run as one run (run type 9) with the core on port 1, a few dozen to
# a few hundred injections down the core (stratosphere to surface).  The ng tables give those rows no site or sample
# time; the launches are in ttea.ac_gc_vertical_profile (all from BLD), joined on the run's date.  No altitudes are
# stored (ttea.ac_gc_profile_analysis is empty), so every core injection is drawn at its flight's launch time.  The
# site buttons choose fECD (FE3 + OTTO) surface data for the same compound; the AirCore points are always shown.
BLD1_INST_NUM = 220
_FE3 = [None]


def _fe3_instrument():
    if _FE3[0] is None:
        import logos_instruments as li
        _FE3[0] = li.FE3_Instrument()
    return _FE3[0]


def surface_for(analyte):
    """FE3 and its analyte for a BLD1 analyte: the compound's own name where FE3 has one channel, else '<compound> (P)'
    (FE3's preferred channel, date by date)."""
    fe3 = _fe3_instrument()
    base = re.sub(r'\s*\([^()]*\)\s*$', '', str(analyte))
    names = [n for n in (fe3.analytes or {}) if re.sub(r'\s*\([^()]*\)\s*$', '', n).lower() == base.lower()]
    if not names:
        raise ValueError(f'FE3 does not measure {base}')
    return fe3, (names[0] if len(names) == 1 else f'{base} ({lts.PREFERRED_CHANNEL})')


def aircore_points(inst, analyte, start, end):
    """Every core injection (run type 9, port 1) of the BLD1 AirCore flights launched in [start, end], at the launch
    time, in core order within each flight."""
    pnum = int((inst.analytes or {})[analyte])
    ch = lts._explicit_channel(analyte)
    rows = inst.doquery(f"""
        SELECT v.analysis_datetime, v.run_time, v.mole_fraction, v.rejected, v.ng_mole_fraction_num, v.channel,
               l.launch_datetime, l.num AS flight
        FROM hats.ng_data_processing_view v
        JOIN ttea.ac_gc_vertical_profile l ON l.date = DATE(v.run_time)
        WHERE v.inst_num = %s AND v.run_type_num = 9 AND v.port = 1 AND v.parameter_num = %s
          {'AND v.channel = %s' if ch else ''}
          AND YEAR(l.launch_datetime) BETWEEN %s AND %s
        ORDER BY l.launch_datetime, v.analysis_datetime""",
        [BLD1_INST_NUM, pnum] + ([ch] if ch else []) + [int(start), int(end)]) or []
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    df['analysis_datetime'] = pd.to_datetime(df['analysis_datetime'], utc=True)
    df['launch_datetime'] = pd.to_datetime(df['launch_datetime'], utc=True)
    df['seg'] = df.groupby('flight').cumcount() + 1
    df['nseg'] = df.groupby('flight')['seg'].transform('max')
    return {
        't': _ts(df['launch_datetime']), 'y': _num(df['mole_fraction']), 'site': ['BLD'] * len(df),
        'rej': _ints(df['rejected'].fillna(0)), 'mf': _ints(df['ng_mole_fraction_num']),
        'run': _ts(df['run_time']), 'at': _ts(df['analysis_datetime']), 'ch': _strs(df['channel']),
        'seg': _ints(df['seg']), 'nseg': _ints(df['nseg']),
    }


def bld1_timeseries(inst, analyte, start, end, with_means=True):
    """The BLD1 Timeseries: fECD's datasets for the compound (the site buttons choose among them) plus 'aircore'."""
    if analyte not in (inst.analytes or {}):
        raise ValueError(f'unknown analyte {analyte!r}')
    fe3, name = surface_for(analyte)
    out = timeseries(fe3, name, start, end, with_means)
    out['analyte'] = analyte
    out['surface'] = {'inst': 'fe3', 'analyte': name}
    core = aircore_points(inst, analyte, start, end)
    if core:
        out['sets']['aircore'] = core
    return out


def bld1_sites():
    """The site buttons for BLD1: FE3's (fECD surface) sites, with their latitudes."""
    ts = HeadlessTimeseries(_fe3_instrument())
    return ts.sites_by_lat, ts.site_lat_map


# ── PRS (Perseus PR1 + PR2): the legacy prs_data_view chain, read only ──
# The desktop has no PRS Timeseries tab, so this is the web's own, as the Data view reads PRS: prs_data_view (PR1 58 and
# PR2 238 together), rejected = rejected_other_than_preliminary (tag 318, "preliminary", is a release marker that covers
# much good data, so it does not hide points).  Flask and PFP samples only; PFPs at MLO/MKO are their PFP pseudo-sites,
# as query_flask_data() does.  Flask and pair means come from TimeseriesWidget.build_datasets(); the 10-day and monthly
# means average each sampling event first, as logos_compare's PRS monthly means (query_pr1_monthly_mean_data) do.
# Nothing here writes: PRS is read only on the page (no Multi-Tag), and a point opens its analysis month in the Data view.
PRS_INST_ID = 'prs'
PRS_INST_NUMS = (58, 238)


def prs_samples(inst, analyte, start, end):
    """Every PRS flask and PFP injection with a mole fraction, sampled in [start, end] (years).  sample_datetime comes from
    the events, so its year filter has no index; a flask is analyzed after it is sampled, so analysis_datetime >= the start
    year (indexed) gives the same rows and halves the query (2.4 -> 1.25 s for a compound, 2025-2026)."""
    pnum = (inst.analytes or {}).get(analyte)
    if pnum is None:
        raise ValueError(f'unknown analyte {analyte!r}')
    rows = inst.doquery(f"""
        SELECT v.analysis_num, v.analysis_datetime, v.sample_datetime, v.inst_id, v.sample_id, v.pair_id_num,
               v.event_num, UPPER(v.site) AS site, v.sample_type, v.value,
               v.rejected_other_than_preliminary AS rejected
        FROM hats.prs_data_view v
        WHERE v.inst_num IN ({",".join(map(str, PRS_INST_NUMS))}) AND v.parameter_num = %s
          AND v.sample_type IN ('HATS', 'PFP') AND v.site_num > 0
          AND v.sample_datetime IS NOT NULL AND v.value > -99
          AND {lts.not_test_pair('v.pair_id_num')}
          AND YEAR(v.sample_datetime) BETWEEN %s AND %s
          AND v.analysis_datetime >= %s
        ORDER BY v.sample_datetime, v.analysis_datetime""", [int(pnum), int(start), int(end), f'{int(start)}-01-01']) or []
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df['sample_datetime'] = pd.to_datetime(df['sample_datetime'])
    df['analysis_datetime'] = pd.to_datetime(df['analysis_datetime'])
    df['mole_fraction'] = pd.to_numeric(df.pop('value'), errors='coerce')
    df['rejected'] = pd.to_numeric(df['rejected'], errors='coerce').fillna(0).astype(int)
    df['pair_id_num'] = pd.to_numeric(df['pair_id_num'], errors='coerce').fillna(0).astype(int)
    df['event_num'] = pd.to_numeric(df['event_num'], errors='coerce').fillna(0).astype(int)
    df['run_type_num'] = np.where(df['sample_type'] == 'PFP', 5, 1)        # Perseus_Instrument.SAMPLE_TYPE_NUM
    for pfp_site, base in lts.PFP_SITES.items():
        df.loc[(df['site'] == base) & (df['run_type_num'] == 5), 'site'] = pfp_site
    return df


def prs_means(df):
    """10-day and monthly means of the unrejected PRS samples: each event (site, sample time, event) averaged first."""
    if df is None or df.empty:
        return None, None
    clean = df[(df['rejected'] == 0) & df['mole_fraction'].notna()]
    if clean.empty:
        return None, None
    ev = clean.groupby(['site', 'sample_datetime', 'event_num'], as_index=False)['mole_fraction'].mean()
    return _bins(ev, 'sample_datetime', 'mole_fraction')


def prs_timeseries(inst, analyte, start, end):
    """The PRS Timeseries: its samples ('samples', with the instrument, PR1 or PR2, of each), flask and pair means, and
    the 10-day and monthly means (read with the samples: they cost nothing more)."""
    df = prs_samples(inst, analyte, start, end)
    out = {'analyte': analyte, 'start': int(start), 'end': int(end), 'means': True, 'sets': {}}
    if df.empty:
        return out
    sets = {'samples': {
        't': _ts(df['sample_datetime']), 'y': _num(df['mole_fraction']), 'site': _strs(df['site']),
        'rej': _ints(df['rejected']), 'run': df['analysis_datetime'].dt.strftime('%Y-%m').tolist(),
        'at': _ts(df['analysis_datetime']), 'rt': _ints(df['run_type_num']), 'sid': _strs(df['sample_id']),
        'pair': _ints(df['pair_id_num']), 'inst': _strs(df['inst_id']),
        'mf': _ints(df['analysis_num']),        # what Multi-Tag sends: PRS tags are keyed on analysis and compound
    }}
    # build_datasets() needs only the instrument number of its widget (M4's two-flask rule)
    ds = lts.TimeseriesWidget.build_datasets(types.SimpleNamespace(instrument=inst), df, show_flagged=True)
    sets['flask'] = _means(ds.get('Flask mean'), 'sample_datetime', 'mean', 'std', {'sid': 'sample_id'})
    sets['pair'] = _means(ds.get('Pair mean'), 'sample_datetime', 'mean', 'std', {'pair': 'pair_id_num'})
    sets['tenday'], sets['monthly'] = prs_means(df)
    out['sets'] = {k: v for k, v in sets.items() if v}
    return out


def relstd(inst, analyte, start, end):
    """The desktop's Relative Stddev figure data (query_rel_stddev_data): per run and flask, the mean, s.d., relative
    s.d. (%) and count of the unrejected injections of flask runs, for all of the instrument's sites."""
    ts = HeadlessTimeseries(inst, analyte, start, end)
    df = ts.query_rel_stddev_data(analyte)
    if df is None or df.empty:
        return {'rows': None}
    return {'rows': {
        'run': _ts(df['run_time']), 't': _ts(df['sample_datetime']), 'site': _strs(df['site']), 'sid': _strs(df['sample_id']),
        'pair': _ints(df['pair_id_num']), 'y': _num(df['mixratio']), 'sd': _num(df['stddev']), 'rel': _num(df['relstd'], 4),
        'n': _ints(df['n']),
    }}


EXPORTS = {
    # kind: (instrument number, exporter, every site and all time?, sites: 'all' | 'selected', label)
    'mstar_all': (192, MstarDataExporter, True, 'all', 'All sites and time'),
    'mstar_sel': (192, MstarDataExporter, False, 'selected', 'Selected sites and time'),
    'mstar_monthly': (192, MstarMonthlyExporter, False, 'selected', 'Selected sites, times, monthly means'),
    'mstar_global': (192, MstarGlobalMeansExporter, False, 'all', 'Global means at selected time'),
    'fecd_all': (193, FecdDataExporter, True, 'all', 'All sites and time'),
    'fecd_sel': (193, FecdDataExporter, False, 'selected', 'Selected sites and time'),
}


def export_kinds(inst):
    return [[k, v[4], v[3]] for k, v in EXPORTS.items() if v[0] == inst.inst_num]


def _export_setup(inst, kind, analyte, start, end, sites):
    """The exporter class, the sites and the headless widget for one export kind, as the desktop's Save buttons pick
    them: the 'all' kinds take every site (minus the excluded ones), the others the sites ticked."""
    if kind not in EXPORTS or EXPORTS[kind][0] != inst.inst_num:
        raise ValueError(f'no {kind} export for this instrument')
    _, cls, all_time, which, label = EXPORTS[kind]
    ts = HeadlessTimeseries(inst, analyte, start, end, sites)
    if which == 'all':
        skip = lts.PFP_SITES if cls is FecdDataExporter else lts.MSTAR_EXPORT_EXCLUDE
        use_sites = [s for s in ts.sites_by_lat if s not in skip]
    else:
        use_sites = [s for s in ts.sites_by_lat if s in set(sites or [])]
        if cls is FecdDataExporter:
            use_sites = [s for s in use_sites if s not in lts.PFP_SITES]
        if not use_sites:
            raise ValueError('no sites selected')
    return cls, all_time, label, ts, use_sites


_SYMBOLS = {'o': 'circle', 'D': 'diamond', '.': 'circle', 's': 'square', '^': 'triangle-up', 'v': 'triangle-down', '': None}


def preview(inst, kind, analyte, start, end, sites):
    """What one export would write, for the page's Plot button: the exporter built exactly as for the file, its own
    query_data() and preview_series() (as the desktop's ExportPreviewFigure), so the preview cannot drift from the file."""
    cls, all_time, label, ts, use_sites = _export_setup(inst, kind, analyte, start, end, sites)
    exp = cls.from_timeseries_widget(ts, sites=use_sites, all_time=all_time, analyte=analyte)
    out = {'title': exp.preview_title(), 'label': label, 'rows': 0, 'series': []}
    try:
        out['file'] = exp.default_filename()
    except TypeError:       # FecdDataExporter names a file per site
        out['file'] = 'one file per site'
    df = exp.query_data()
    if df is None or df.empty:
        return out
    out['rows'] = int(len(df))
    for spec in exp.preview_series(df):
        x = pd.Series(spec['x']).reset_index(drop=True)
        y = pd.Series(spec['y']).reset_index(drop=True)
        yerr = spec.get('yerr')
        item = {
            'label': str(spec['label']), 'site': spec.get('site'),
            'colour': _hex(spec['colour']) if spec.get('colour') else None,
            'x': _ts(x), 'y': _num(y),
            'marker': _SYMBOLS.get(spec.get('marker', 'o'), 'circle'), 'line': bool(spec.get('linestyle')),
            'width': float(spec.get('linewidth', 1.0)), 'size': float(spec.get('markersize', 4)),
            'background': bool(spec.get('background', False)), 'z': int(spec.get('zorder', 3)),
        }
        if yerr is not None:
            e = _num(pd.Series(yerr).reset_index(drop=True))
            if any(v is not None for v in e):
                item['yerr'] = e
        out['series'].append(item)
    out['series'].sort(key=lambda d: d['z'])        # matplotlib's zorder: higher drawn later
    return out


def export(inst, kind, analyte, start, end, sites, all_analytes=False):
    """Write one export (or one per analyte) as the desktop's Save buttons do, into a scratch directory, and return
    the file, or a zip of the files."""
    cls, all_time, label, ts, use_sites = _export_setup(inst, kind, analyte, start, end, sites)
    names = list(ts.analytes) if all_analytes and cls is not FecdDataExporter else [analyte]
    with tempfile.TemporaryDirectory(prefix='logos_ts_') as tmp:
        written, empty, failed = [], [], []
        for name in names:
            exp = cls.from_timeseries_widget(ts, sites=use_sites, all_time=all_time, analyte=name)
            try:
                if getattr(exp, 'WRITES_DIRECTORY', False):
                    if exp.export_all(tmp):
                        written = sorted(os.listdir(tmp))
                    else:
                        empty.append(name)
                else:
                    path = os.path.join(tmp, exp.default_filename())
                    (written.append(os.path.basename(path)) if exp.export(path) else empty.append(name))
            except Exception as e:      # one bad analyte doesn't stop the others
                failed.append(f'{name}: {e}')
        if not written:
            raise ValueError('no data for that selection' + (f" ({'; '.join(failed)})" if failed else ''))
        if len(written) == 1:
            fname = written[0]
            with open(os.path.join(tmp, fname), 'rb') as f:
                data = f.read()
        else:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
                for fname in written:
                    z.write(os.path.join(tmp, fname), fname)
            data = buf.getvalue()
            fname = f"{inst.inst_id}_{kind}_{'all_analytes' if all_analytes else re.sub(r'[^A-Za-z0-9]+', '_', analyte)}.zip"
    return {'name': fname, 'b64': base64.b64encode(data).decode('ascii'), 'files': len(written),
            'empty': empty, 'failed': failed, 'label': label}
