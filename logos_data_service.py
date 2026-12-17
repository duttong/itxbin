#!/usr/bin/env python3
"""Calculation service behind the omi page hats/logos_data.php.

A long-running process that keeps pandas, statsmodels and the LOGOS
instrument classes loaded, so the page gets the same smoothing,
normalization and mole fractions as logos_data and the batch scripts
without paying Python's start-up on every request.

Protocol: one JSON object per line in, one JSON object per line out, over a
unix socket (default /dev/shm/logos_data.sock; /tmp is private to php-fpm on
omi). Only the web server's user and the user running the service may
connect (SO_PEERCRED).

The page decides who may do what (dbutils app permissions, app 'lds', as
logos_integ.php) and sends the signed-in person as "user" and their role on
the instrument as "role" (rw, admin or null = view only). Anything that
writes must require a role here too.

    {"op": "ping"}
    {"op": "init", "inst": "m4"}                 analytes, run types, tag names
    {"op": "runs", "inst": "m4", "start": "2026-10-01", "end": "2026-11-30"}
    {"op": "load", "inst": "m4", "pnum": 29, "channel": null, "run": "2026-10-22 09:28:00"}
    {"op": "smooth", ...as load..., "detrend": 5}   the run with another smoothing (preview)
    {"op": "chrom", "inst": "m4", "channel": null, "t": "2026-10-22 10:01:00",
     "data": true, "analyte": "HFC-134a", "mf_num": 123}   the chromatogram trace, peak window and
                                                 the stored integration (GCwerks' or logosint's)
    {"op": "thermo", "inst": "m4", "run": "2026-11-13 11:13:00"}   the M4 GSPC thermocouples against the
                                                 run log's cryogen and valve timing (the Figures tab's figure)
    {"op": "trend", "inst": "m4", "col": "net_pressure", "start": "2025-01-01", "end": "2026-12-31 23:59:59"}
                                                 one Additional value for every injection in the dates (Trends figure)

    {"op": "tag", ...as load..., "mf_nums": [..], "tag": 141, "apply": true, "detrend": null, "save": true}
                                                 (with "save" the run is saved as by op save, in the same request)
    {"op": "comment", ...as load..., "mf_nums": [..], "comment": "text"}
    {"op": "save", ...as load..., "detrend": null}
    {"op": "copyall", ...as load..., "adds": {"<analysis_num>": [tags]}, "removes": {...}}
    {"op": "runnote", "inst": "m4", "run": "2026-11-12 12:46:00"}           -> {notes, updated}
    {"op": "runnotesave", "inst": "m4", "run": "...", "notes": "text"}   (empty removes them)
    {"op": "jobs", "inst": "m4"} | {"op": "jobs", "num": 12}            Load page jobs (hats.ng_ingest_jobs)
    {"op": "jobqueue", "inst": "fe3", "action": "reload", "start": "2026-10-01", "end": "2026-10-31", "update_gcwerks": false}
    {"op": "jobqueue", "inst": "ie3-smo", "action": "recalc", "start": "2026-11-01", "analytes": ["22:b", "114:c"]}   some analytes
    {"op": "jobqueue", "inst": "brw", "action": "means", "pnum": 22}  in situ monthly means of one analyte (no pnum: all)
    {"op": "jobcancel", "inst": "fe3", "num": 12}

    The Timeseries view (logosdata/logos_timeseries_web.py has the details):
    {"op": "tsinit", "inst": "m4"}  {"op": "ts", "inst": "m4", "analyte": "CFC-11", "start": 2022, "end": 2026}
    {"op": "tstags", "inst": "m4", "mf_nums": [..]}   {"op": "tstag", ..., "tag": 141, "apply": true}
    {"op": "tscomment", ..., "comment": "text"}       {"op": "tsexport", "inst": "m4", "kind": "mstar_sel", ...}
    {"op": "tsrelstd", "inst": "m4", "analyte": "CFC-11", "start": 2025, "end": 2026}   the Relative Stddev figure
    {"op": "tspreview", "inst": "m4", "kind": "mstar_global", ...}  what an export would write (the Plot button)

PRS (page id pr1, Perseus PR1 + PR2) is read only (READ_ONLY_INSTS) but for its tags (TAG_ONLY_INSTS): a month at a time of
the legacy prs_data_view data, with its hats.flags_internal tags; smoothing, saving and run notes are refused for it, Load
jobs are not. Its chromatograms (op chrom) are read from the Perseus-1 GCwerks folder, as M4's: the quantitation ion and
GCwerks' stored integration.  Being built (PRS still runs on DataQC): people with rw on pr1 (lds app grants) may tag (tag,
comment, copyall: to the compounds checked, S tags included) with DataQC's rules (Perseus_Scripts' prs_tags.py), see the Lowess curve their S tags give
(prs_lowess.py), recalculate a compound and month at once (prsrecalc: prs_recalc.recalc_period) and queue recalc jobs of
every compound (prs_recalc.py through prs_ingest.py --steps recalc).
Its Timeseries (prs_timeseries() in logos_timeseries_web.py) tags samples (tstag/tstags/tscomment with the analyte: prs_ts_tag,
_ts_prs*; no S tags) and has no Relative Stddev.

tag, comment, save, copyall, runnotesave, jobqueue, jobcancel, tstag and tscomment change the database and need "role" rw or admin. They call the
same instrument and tagging code as logos_data. The account running the
service decides what it can write: its ~/.db_rw.cnf login.

Run on omi:  logos_data_service.py [--socket PATH] [--web-user apache] [--dry-run FILE]
"""

import argparse
import configparser
import json
import os
import pwd
import re
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, 'logosdata'))
# Perseus_Scripts (github duttong/Perseus_Scripts): deployed next to this script as Perseus_Scripts/, checked out as pr1/
for _prs in ('Perseus_Scripts', 'pr1'):
    if os.path.isfile(os.path.join(_HERE, _prs, 'prs_tags.py')):
        sys.path.append(os.path.join(_HERE, _prs))
        break

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.colors as mcolors

import logos_instruments as li
import m4_thermocouples
import integ_source
import cal_week
import ie3_batch
import cats_batch
import logos_dates
import logos_jobs
import logos_timeseries_web as tsweb
from gcwerks_chromatogram import (GCWerksPeakIntegration, _analyte_name_aliases, _peak_result_analyte_prefix, find_gcwerks_chromatogram,
                                  find_gcwerks_peakid_file, read_gcwerks_peak_windows,
                                  gcwerks_channel_number, gcwerks_focus_limits,
                                  gcwerks_ms_quantitation_mass, gcwerks_ms_quantitation_masses, gcwerks_peak_window, gcwerks_run_integrations,
                                  read_gcwerks_chromatogram, read_gcwerks_ms_chromatogram)
from logos_tagging import (AUTO_TAG_NUMS, TagCRUDMixin, _INFO_TAG_DESCRIPTIONS, _INFO_TAG_NUMS, _TAG_LAYOUT,
                           _USER_REMOVABLE_AUTO_TAGS)

DEFAULT_SOCKET = '/dev/shm/logos_data.sock'
MAX_LINE = 1 << 20

_lock = threading.Lock()        # one request at a time: the instruments share DB connections
_instruments = {}
_started = time.time()


DRY_RUN = None      # with --dry-run: the file that statements which would change the database go to


class DryRunDB:
    """Stands in for an instrument's database connection: reads pass through,
    anything else is written to the --dry-run file and not run."""

    def __init__(self, db):
        self._db = db

    def __getattr__(self, name):
        return getattr(self._db, name)

    @staticmethod
    def _note(sql, params):
        with open(DRY_RUN, 'a') as f:
            f.write(json.dumps({'sql': ' '.join(str(sql).split()), 'params': params}, default=str) + '\n')

    def doquery(self, sql, params=None, *args, **kwargs):
        if str(sql).lstrip().split(None, 1)[0].upper() in ('SELECT', 'SHOW', 'WITH'):
            return self._db.doquery(sql, params, *args, **kwargs)
        self._note(sql, params)
        return []

    def doMultiInsert(self, sql, params, all=False, *args, **kwargs):
        if all:
            self._note(sql, params)
            return True
        return False        # keep batching; the caller's final all=True call is the one noted


# The page's instrument ids (logos_integ's, where it has the instrument) -> (class id, site).
PAGE_INSTS = {
    'm4': ('m4', None), 'fe3': ('fe3', None), 'bld1': ('bld1', None),
    'ie3-smo': ('ie3', 'smo'),
    'brw': ('cats', 'brw'), 'sum': ('cats', 'sum'), 'nwr': ('cats', 'nwr'), 'mlo': ('cats', 'mlo'),
    'spo': ('cats', 'spo'), 'smo_cats': ('cats', 'smo'),
    'pr1': ('prs', None),       # Perseus PR1 + PR2 (lds rights and logos_integ use 'pr1'), from the legacy hats.analysis tables
}
# Instruments whose mole fractions the page does not change: PRS's come from the legacy chain in hats.mole_fractions (DataQC's,
# or prs_recalc), so there is no smoothing method or Save for it here.  Load jobs are still allowed (logos_jobs.INSTS).
READ_ONLY_INSTS = frozenset({'prs'})
# Read-only instruments whose tags the page still writes, and recalculates from (PRS: Perseus_Scripts' prs_tags, prs_recalc).
TAG_ONLY_INSTS = frozenset({'prs'})
# Flask instruments listed by calendar month instead of by GC run (PRS has no run_time: a month of continuous traffic).
MONTH_RUN_INSTS = frozenset({'prs'})


def _db_alive(obj):
    """False when a cached object's MySQL connection has gone (the server drops it after wait_timeout while the page sits
    idle), so it is rebuilt with a fresh one before a write uses it instead of failing with 2006/2013."""
    try:
        obj.db._conn.ping()
        return True
    except Exception:
        return False


def instrument_for(page_id, site=None):
    if page_id not in PAGE_INSTS:
        raise ValueError(f'unknown instrument {page_id!r}')
    if page_id in _instruments and not _db_alive(_instruments[page_id]):
        del _instruments[page_id]
    if page_id not in _instruments:
        cls_id, site = PAGE_INSTS[page_id]
        cls = getattr(li, f'{cls_id.upper()}_Instrument')
        obj = cls(site=site) if site else cls()
        if DRY_RUN:
            obj.db = DryRunDB(obj.db)
            obj.doquery = obj.db.doquery
        _instruments[page_id] = obj
    return _instruments[page_id]


def is_insitu(inst):
    return inst.inst_id in ('ie3', 'cats')


def is_read_only(inst):
    return inst.inst_id in READ_ONLY_INSTS


def by_month(inst):
    """True where the run list is calendar months (in situ, PRS), not GC run times."""
    return is_insitu(inst) or inst.inst_id in MONTH_RUN_INSTS


def prs_inst_sql(inst):
    """The inst_num IN (...) list of PRS's instruments (PR1, PR2)."""
    return ','.join(str(int(n)) for n in inst.inst_nums)


def id_column(inst):
    """The DataFrame column holding each row's mole fraction primary key (PRS: analysis_num; its tags are keyed on
    analysis_num and parameter_num, and a load holds one compound)."""
    if inst.inst_id == 'prs':
        return 'analysis_num'
    return _TagHost(inst)._tag_table_info()[3]


# name on the page: (DataFrame column, kind)
POINT_COLUMNS = {
    't': ('analysis_datetime', 'time'), 'run': ('run_time', 'time'), 'rt': ('run_type_num', 'num'),
    'port': ('port', 'num'), 'pidx': ('port_idx', 'num'), 'plabel': ('port_label', 'str'),
    'pcolor': ('port_color', 'color'), 'pmarker': ('port_marker', 'str'),
    'smoothed': ('smoothed', 'num'), 'ratio': ('normalized_resp', 'num'), 'mf': ('mole_fraction', 'num'),
    'rej': ('rejected', 'num'), 'det': ('detrend_method_num', 'num'), 'site': ('site', 'str'),
    'sample_id': ('sample_id', 'str'), 'pair_id': ('pair_id_num', 'num'), 'port_info': ('port_info', 'str'),
    'tank': ('tank_serial_num', 'str'), 'netp': ('net_pressure', 'num'), 'sample_t': ('sample_datetime', 'time'),
    'comments': ('status_comments', 'str'), 'flask_port': ('flask_port', 'num'), 'cal_date': ('cal_date', 'str'),
    'anum': ('analysis_num', 'num'), 'channel': ('channel', 'str'),
    'test': ('test_num', 'num'),        # equipment test number of a Test run (ng_analysis.test_num; 0 = none)
}


def _column(s, kind):
    if kind == 'time':
        t = pd.to_datetime(s, errors='coerce', utc=True)
        return t.dt.strftime('%Y-%m-%d %H:%M:%S').where(t.notna(), None).tolist()
    if kind == 'num':
        # None for a missing value, an int for a whole one, a float otherwise; vectorized (a Python loop was most of points_json)
        a = pd.to_numeric(s, errors='coerce').to_numpy(dtype=float)
        ok = np.isfinite(a)
        whole = ok & (a == np.floor(a)) & (np.abs(a) < 1e15)
        out = np.full(len(a), None, dtype=object)
        out[whole] = a[whole].astype(np.int64).astype(object)
        part = ok & ~whole
        out[part] = a[part].astype(object)
        return out.tolist()
    if kind == 'color':
        cache = {}
        out = []
        for v in s:
            k = v if isinstance(v, str) else tuple(v) if v is not None and not np.isscalar(v) else v
            if k not in cache:
                try:
                    cache[k] = mcolors.to_hex(k)
                except (ValueError, TypeError):
                    cache[k] = '#808080'
            out.append(cache[k])
        return out
    return [None if v is None or (isinstance(v, float) and np.isnan(v)) or str(v) in ('', 'nan', 'None', 'NaT', '<NA>')
            else str(v) for v in s]


def points_json(instrument, df, detrend=False):
    """The run's rows as columns, for the page.  detrend adds the reference smoothing summary, which
    only a load or a change of rejected points alters (not smoothing, saving or recalculating)."""
    out = {}
    resp = instrument.response_type
    if resp in df.columns:
        out['resp'] = _column(df[resp], 'num')
    for name, (col, kind) in POINT_COLUMNS.items():
        if col in df.columns:
            out[name] = _column(df[col], kind)
    idc = id_column(instrument)
    out['mfnum'] = _column(df[idc], 'num') if idc in df.columns else [None] * len(df)
    out['extra'] = {c: _column(df[c], 'num') for c in getattr(instrument, 'ADDITIONAL_DATA_COLUMNS', ()) if c in df.columns}
    out.update(_event_columns(instrument, df))
    out.update(_tank_fill_column(instrument, df))
    if instrument.inst_id == 'prs':
        # which of PR1/PR2 ran each point, and prs_data_view's suspicious (the info overlay's flag where PRS has no info tags)
        if 'inst_id' in df.columns:
            out['inst'] = _column(df['inst_id'], 'str')
        if 'suspicious' in df.columns:
            out['susp'] = _column(df['suspicious'], 'num')
    if instrument.inst_id == 'prs':
        out['detrend'] = None       # no reference smoothing box (S tags): the page then skips op_detrend, which loads the month again
    elif detrend:
        out['detrend'] = detrend_summary(instrument, df)
    return out


def _tank_fill_column(instrument, df):
    """'tfill': the fill code (reftank.fill) of each point's tank at its analysis time, the tank's latest fill on or
    before that date, for the header's Tanks link (LogosTanks takes SERIAL:FILLCODE).  None for points without a tank."""
    if is_insitu(instrument) or 'tank_serial_num' not in df.columns or df.empty:
        return {}
    serials = sorted({str(x).strip() for x in df['tank_serial_num'].dropna() if str(x).strip() not in ('', '0', 'None', 'nan')})
    if not serials:
        return {}
    rows = instrument.doquery(f"SELECT serial_number, code, `date` FROM reftank.fill WHERE serial_number IN "
                              f"({','.join(['%s'] * len(serials))}) ORDER BY serial_number, `date`", serials) or []
    fills = {}
    for r in rows:
        if r['date'] is not None and r['code']:
            fills.setdefault(str(r['serial_number']).upper(), []).append((pd.Timestamp(r['date']), str(r['code'])))
    when = pd.to_datetime(df['analysis_datetime'], errors='coerce', utc=True).dt.tz_localize(None) \
        if 'analysis_datetime' in df.columns else pd.Series([pd.NaT] * len(df), index=df.index)
    out = []
    for serial, t in zip(df['tank_serial_num'], when):
        code = None
        for d, c in fills.get(str(serial).strip().upper(), []):
            if pd.notna(t) and d <= t:
                code = c
        out.append(code)
    return {'tfill': out}


def _event_columns(instrument, df):
    """Each point's sample event, for the Point box's Sample ID link to om2 Event Edit: 'hev' = the HATS flask event
    (ng_analysis.hatsflask_event_num), 'cev' = the CCGG event (ccgg_event_num), None where there is none.  Flask
    instruments only (in situ rows have no events); the processing view carries neither, so one indexed read."""
    if is_insitu(instrument) or 'analysis_num' not in df.columns or df.empty:
        return {}
    nums = sorted({int(x) for x in pd.to_numeric(df['analysis_num'], errors='coerce').dropna()})
    if not nums:
        return {}
    if instrument.inst_id == 'prs':
        # hats.analysis: hatsflask_event_num for HATS flasks; event_num is the ccgg.flask_event of the others (PFP, CCGG),
        # while a HATS row's event_num is what was parsed from its sample name (a pair id before 2026-08-29), so not used.
        rows = instrument.doquery(f"SELECT num, hatsflask_event_num AS h, IF(sample_type = 'HATS', NULL, event_num) AS c "
                                  f"FROM hats.analysis WHERE num IN ({','.join(map(str, nums))})") or []
    else:
        rows = instrument.doquery(f"SELECT num, hatsflask_event_num AS h, ccgg_event_num AS c FROM hats.ng_analysis "
                                  f"WHERE num IN ({','.join(map(str, nums))})") or []
    ev = {int(r['num']): (int(r['h'] or 0) or None, int(r['c'] or 0) or None) for r in rows}
    keys = [ev.get(int(a), (None, None)) if pd.notna(a) else (None, None)
            for a in pd.to_numeric(df['analysis_num'], errors='coerce')]
    return {'hev': [h for h, _ in keys], 'cev': [c for _, c in keys]}


DETREND_LABELS = {1: 'Pt-to-pt', 3: '2-pt avg', 2: 'Lowess 5', 4: '3-pt box', 6: '5-pt box', 5: 'Lowess 10'}


def detrend_summary(instrument, df):
    """The Response/Ratio plots' reference smoothing box, as logos_data's legend shows it: each
    smoothing method's RMS of the sample pairs (of the reference tank on BLD1), least to most
    smoothing, and the method the margin rule picks.  None for in situ instruments and on any failure."""
    if is_insitu(instrument) or instrument.inst_id == 'prs' or 'rejected' not in df.columns:
        return None
    try:
        order = [1, 3, 2, 4, 6, 5]
        stats, best, _ = instrument.norm.detrend_stats_for_run(df, methods=order, margin_frac=0.2, drop_outlier=True, verbose=False)
        if stats.empty:
            return None
        rms = dict(zip(stats['detrend_method_num'], stats['rep_resp_rms']))
        # a method with nothing to compare (no pairs: sample_diffs gives 0.0, n=0) is left out, not shown as 0.0000
        ncol = 'pair_resp_n' if 'pair_resp_n' in stats.columns else 'rep_resp_n' if 'rep_resp_n' in stats.columns else None
        count = dict(zip(stats['detrend_method_num'], stats[ncol])) if ncol else {}
        rows = [[m, DETREND_LABELS[m], round(float(rms[m]), 4)] for m in order
                if m in rms and np.isfinite(rms[m]) and (not count or count.get(m, 0) > 0)]
        inst_num = int(df['inst_num'].iloc[0]) if 'inst_num' in df.columns and len(df) else int(instrument.inst_num)
        return {'title': 'SD of reference' if inst_num == 220 else 'Sample Pair RMS', 'rows': rows,
                'best': int(best) if best is not None else None} if rows else None
    except Exception as e:
        print(f'detrend summary: {e}', flush=True)
        return None


def tags_for(instrument, df):
    """{row position: [[tag_num, comment], ...]} from the instrument's tag table."""
    if instrument.inst_id == 'prs':
        return prs_tags_for(instrument, df)
    tag_table, tag_key, _mf_table, idc = _TagHost(instrument)._tag_table_info()
    if idc not in df.columns:
        return {}
    nums = pd.to_numeric(df[idc], errors='coerce')
    ids = sorted({int(n) for n in nums.dropna()})
    by_mf = {}
    for i in range(0, len(ids), 5000):
        rows = instrument.doquery(
            f'SELECT {tag_key} n, tag_num t, comment c FROM {tag_table} '
            f"WHERE {tag_key} IN ({','.join(map(str, ids[i:i + 5000]))}) ORDER BY tag_num") or []
        for r in rows:
            by_mf.setdefault(int(r['n']), []).append([int(r['t']), r['c'] or ''])
    return {str(i): by_mf[int(n)] for i, n in enumerate(nums) if pd.notna(n) and int(n) in by_mf}


def prs_tags_for(instrument, df):
    """PRS tags, read only: hats.flags_internal rows of the analyte, by (analysis_num, parameter_num), what
    prs_data_view's rejected and suspicious come from.  The same {row position: [[tag_num, comment], ...]}."""
    if df.empty or not {'analysis_num', 'parameter_num'} <= set(df.columns):
        return {}
    anums = pd.to_numeric(df['analysis_num'], errors='coerce')
    ids = sorted({int(n) for n in anums.dropna()})
    pnum = int(df['parameter_num'].iloc[0])
    by_anum = {}
    for i in range(0, len(ids), 5000):
        rows = instrument.doquery(
            'SELECT analysis_num n, tag_num t, comment c FROM hats.flags_internal '
            f"WHERE parameter_num = %s AND tag_num IS NOT NULL AND analysis_num IN ({','.join(map(str, ids[i:i + 5000]))}) "
            'ORDER BY tag_num', [pnum]) or []
        for r in rows:
            by_anum.setdefault(int(r['n']), []).append([int(r['t']), r['c'] or ''])
    return {str(i): by_anum[int(n)] for i, n in enumerate(anums) if pd.notna(n) and int(n) in by_anum}


_tagdict = None
_tagdict_at = 0.0
TAGDICT_TTL = 600       # seconds: a tag added to ccgg.tag_view shows up without restarting the service


def tag_dictionary(instrument):
    """tag_num -> [flag, name, reject]; re-read every TAGDICT_TTL seconds."""
    global _tagdict, _tagdict_at
    if _tagdict is None or time.time() - _tagdict_at > TAGDICT_TTL:
        _tagdict_at = time.time()
        rows = instrument.doquery('SELECT tag_num, flag, name, reject FROM ccgg.tag_view') or []
        _tagdict = {str(int(r['tag_num'])): [r['flag'] or '', r['name'] or '', int(r['reject'] or 0)] for r in rows}
        for num, desc in _INFO_TAG_DESCRIPTIONS.items():        # the panel's own wording for info tags
            _tagdict.setdefault(str(num), ['', desc, 0])
    return _tagdict


def channel_of(name):
    """The channel in an analyte's display name ("CFC12 (b)" -> 'b'), or None."""
    m = re.search(r'\((\w+)\)\s*$', name)
    return m.group(1) if m else None


def analyte_list(instrument):
    return [{'name': name, 'pnum': int(pnum), 'channel': channel_of(name)} for name, pnum in instrument.analytes.items()]


def shown_analytes(inst, cfg):
    """analyte_list(inst) cut to the names in logos_data.conf's `analytes` (the web pages' lists only): [instrument.<id>],
    or for one CATS site [instrument.cats.<site>], which wins.  No setting, or an empty one, shows every analyte.  The
    rest stay analytes of the instrument: Copy Tags to all, refits and the batches still cover them."""
    known = analyte_list(inst)
    section = f'instrument.{inst.inst_id}'
    site = f"{section}.{getattr(inst, 'site', None)}"
    names = cfg.get(site, 'analytes', fallback=None)
    if names is None:
        names = cfg.get(section, 'analytes', fallback='')
    want = {n.strip() for n in names.split(',') if n.strip()}
    return [a for a in known if a['name'] in want] or known


# The instruments whose analytes carry usage ranges (hats.analyte_list start_date / end_date, sql/analyte_list_prs_dates.sql):
# the page greys an analyte not measured in its dates.  PRS only for now; others' dates are not curated.
ANALYTE_RANGE_INSTS = {'prs'}


def analyte_ranges(instrument):
    """{display name: [first, last] ('YYYY-MM-DD', last None = still measured) or None (never measured)} for the
    instrument's analytes, from hats.analyte_list start_date / end_date of each of its inst_nums (PRS: PR1 and PR2, an
    analyte counts on either).  A row with end_date <= start_date was never measured on that instrument.  An analyte
    with no dates (NULL or 0000-00-00 start) is left out: always shown.  {} for the other instruments."""
    if instrument.inst_id not in ANALYTE_RANGE_INSTS:
        return {}
    nums = getattr(instrument, 'inst_nums', None) or (instrument.inst_num,)
    rows = instrument.db.doquery(
        'SELECT CAST(param_num AS UNSIGNED) AS pnum, CAST(start_date AS CHAR) AS s, CAST(end_date AS CHAR) AS e '
        f"FROM hats.analyte_list WHERE inst_num IN ({','.join(str(int(n)) for n in nums)})") or []
    by = {}
    for r in rows:
        by.setdefault(int(r['pnum']), []).append((r['s'], r['e']))
    good = lambda d: d is not None and not str(d).startswith('0000')
    out = {}
    for name, pnum in instrument.analytes.items():
        spans = by.get(int(pnum))
        if not spans or not all(good(s) for s, _ in spans):
            continue
        used = [(s[:10], e[:10] if good(e) else None) for s, e in spans if not good(e) or e > s]
        if not used:
            out[name] = None
            continue
        out[name] = [min(s for s, _ in used), None if any(e is None for _, e in used) else max(e for _, e in used)]
    return out


# Analytes tagged and recalculated together (the batch does them as one), by instrument class id: checking one of them
# among the page's analyte boxes takes the others along.
LINKED_PNUMS = {'m4': [(32, 178)]}          # M4 CFC-113 and CFC-113a, deconvolved as a pair


def tag_targets(inst, names, current=None, analytes=None):
    """The page's analyte boxes (display names) -> [{'name', 'pnum', 'channel'}] in the instrument's order, with the
    analyte shown (current) and any linked to a checked one; None (no list sent) = every analyte.
    analytes: {name: pnum} when the view names them otherwise (the in situ Timeseries: one stream per compound, no
    channel, so a compound there stands for every channel it has)."""
    if names is None:
        return None
    if isinstance(names, str):
        names = [n for n in names.split(',') if n.strip()]
    known = ([{'name': n, 'pnum': int(p), 'channel': None} for n, p in analytes.items()] if analytes is not None
             else analyte_list(inst))
    by = {a['name']: a for a in known}
    want = {str(n) for n in names}
    bad = sorted(want - set(by))
    if bad:
        raise ValueError(f"not {inst.inst_id} analytes: {', '.join(bad)}")
    if current in by:
        want.add(current)
    for group in LINKED_PNUMS.get(inst.inst_id, []):
        if any(by[n]['pnum'] in group for n in want):
            want |= {a['name'] for a in known if a['pnum'] in group}
    return [a for a in known if a['name'] in want]


def _pairs_of(targets):
    """tag_targets() -> the [(parameter_num, channel or None)] the instrument's SQL filter takes; None stays None."""
    return None if targets is None else [(a['pnum'], a['channel']) for a in targets]


def op_ping(req):
    return {'ok': True, 'pid': os.getpid(), 'up_s': round(time.time() - _started, 1),
            'instruments': sorted(_instruments)}


_last_data = {}        # page instrument id -> (when read, 'YYYY-MM-DD HH:MM:SS' or None)


def last_data_time(page_id, inst):
    """The latest run (or in situ analysis) of an instrument, so the page can open on its last data when it has been
    discontinued.  Read at most every ten minutes."""
    hit = _last_data.get(page_id)
    if hit and time.time() - hit[0] < 600:
        return hit[1]
    if is_insitu(inst):      # an in situ run_time is when a continuous GC run began (weeks ago): the latest analysis counts
        rows = inst.doquery('SELECT MAX(analysis_time) t FROM hats.ng_insitu_analysis WHERE inst_num = %s AND site_num = %s',
                            [int(inst.inst_num), int(inst.site_num)])
    elif inst.inst_id == 'prs':
        rows = inst.doquery(f'SELECT MAX(analysis_datetime) t FROM hats.analysis WHERE inst_num IN ({prs_inst_sql(inst)})')
    else:
        rows = inst.doquery('SELECT MAX(run_time) t FROM hats.ng_analysis WHERE inst_num = %s', [int(inst.inst_num)])
    t = rows[0]['t'] if rows and rows[0]['t'] is not None else None
    t = pd.Timestamp(t).strftime('%Y-%m-%d %H:%M:%S') if t is not None else None
    _last_data[page_id] = (time.time(), t)
    return t


def op_palette(req):
    """The Data view's point colours for an instrument, as rules logos_integ's results plot applies to its GCwerks rows
    (run type k, port p) so both pages colour alike.  Mirrors each instrument's add_port_labels():
    PRS by sample type (= GCwerks run type); M4 standards red, zero air black, flasks and PFPs by site, the rest grey;
    FE3 and BLD1 by fixed port colours, FE3 flasks by site; IE3/CATS tab20 in sorted port order.  Sites (jet by latitude,
    site_colors()) apply to rows logos_integ finds a flask or PFP event for (its ?a=sites).  M4's darker shades for a
    second PFP package from one site in a run are not reproduced."""
    inst = instrument_for(req['inst'])
    hx = mcolors.to_hex
    out = {'types': {}, 'ports': {}, 'sites': {}, 'tab20': None, 'other': None}
    if inst.inst_id == 'prs':
        out['types'] = {k: hx(v) for k, v in inst.SAMPLE_TYPE_COLORS.items()}
        out['other'] = hx('gray')
    elif inst.inst_id in ('m4', 'fe3', 'bld1'):
        if inst.inst_id in ('m4', 'fe3'):
            out['sites'] = {str(k): hx(v) for k, v in inst.site_colors().items()}
        if inst.inst_id == 'm4':
            out['types'] = {'std': hx('red'), 'zero': hx('black')}
        else:
            out['ports'] = {str(k): hx(v) for k, v in inst.COLOR_MAP.items()}
        out['other'] = hx('gray')
    elif is_insitu(inst):
        cmap = matplotlib.colormaps['tab20']
        out['tab20'] = [hx(cmap(i)) for i in range(20)]
    return out


def op_init(req):
    """What the page needs once per instrument."""
    inst = instrument_for(req['inst'])
    cfg = configparser.ConfigParser()
    cfg.read(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logosdata', 'logos_data.conf'))
    section = f'instrument.{inst.inst_id}'
    by_type = inst.inst_id in ('m4', 'prs')      # what Samples/Standard autoscaling keys on, as logos_data
    if is_insitu(inst):
        run_types = [['All', None], ['Air Samples', None], ['Calibrations', None]]
    elif inst.inst_id == 'prs':
        # A PRS month holds every sample type: the run type picks the points shown (its run_type_num, the plot's group),
        # not the months listed.
        run_types = [[k, None if v is None else int(inst.SAMPLE_TYPE_NUM[v])] for k, v in inst.RUN_TYPE_MAP.items()]
    else:
        run_types = [[k, v] for k, v in inst.RUN_TYPE_MAP.items()]
    return {
        'insitu': is_insitu(inst),
        'read_only': is_read_only(inst),
        'months': by_month(inst),
        'chrom': True,
        'last_data': last_data_time(req['inst'], inst),
        'poly_cal': inst.inst_id in POLY_CAL_INSTS,
        'week_cal': inst.inst_id in WEEK_CAL_INSTS,
        'week_methods': {str(k): v for k, v in inst.MF_METHOD_LABELS.items()} if inst.inst_id in WEEK_CAL_INSTS else None,
        'additional': [c for c in getattr(inst, 'ADDITIONAL_DATA_COLUMNS', ())],
        'trend': inst.inst_id in TREND_INSTS,       # the Trends figure (op trend)
        'trend_values': trend_values(inst) if inst.inst_id in TREND_INSTS else None,
        'autoscale': {
            'by': 'rt' if by_type else 'port',
            'exclude': list(getattr(inst, 'EXCLUDE', []) or []),
            'standard': getattr(inst, 'STANDARD_RUN_TYPE', None) if by_type else getattr(inst, 'STANDARD_PORT_NUM', None),
            'standard_ports': list(getattr(inst, 'AUTOSCALE_STANDARD_PORTS', None) or []),
        },
        'analytes': shown_analytes(inst, cfg),
        'analyte_ranges': analyte_ranges(inst),      # PRS: when each analyte was measured (the page greys the others)
        'default_analyte': cfg.get(section, 'default_analyte', fallback=None),
        'run_types': run_types,
        'response': inst.response_type,
        'start': str(inst.start_date)[:8],
        'legend_chronological': bool(getattr(inst, 'LEGEND_CHRONOLOGICAL', False)),
        'standard_run_type': getattr(inst, 'STANDARD_RUN_TYPE', None),
        'marker_size': inst.BASE_MARKER_SIZE,
        'tags': tag_dictionary(inst),
        'auto_tags': sorted(AUTO_TAG_NUMS),
        'info_tags': sorted(_INFO_TAG_NUMS),
        # PRS has its own panel (prs_tags); [] keeps an older page's Multi-Tag button
        'tag_layout': [] if inst.inst_id == 'prs' else [[section, [list(e) for e in entries]] for section, entries in _TAG_LAYOUT],
        'linked_pnums': [list(g) for g in LINKED_PNUMS.get(inst.inst_id, [])],    # analyte boxes: checked together
        # month lists: several contiguous months shown at once (run id YYYY-MM..YYYY-MM); 0 = one at a time
        'span_max': SPAN_MAX_MONTHS if by_month(inst) else 0, 'prs_recalc_max': PRS_RECALC_MAX_MONTHS,
        'tag_only': inst.inst_id in TAG_ONLY_INSTS,     # PRS: tags and recalcs (rw on pr1, which the page checks), no Save
        'prs_tags': prs_tag_panel(inst) if inst.inst_id == 'prs' else None,
        'removable_auto_tags': sorted(_USER_REMOVABLE_AUTO_TAGS),
        'change_run_type': not by_month(inst) and not is_read_only(inst) and _conf_bool(inst, 'change_run_type'),
        'dry_run': bool(DRY_RUN),
    }


def op_runs(req):
    """Every run in a date range with its run types: [[run_time, [types]], ...].  The in situ
    instruments have no runs: theirs are calendar months, ["YYYY-MM", []]."""
    inst = instrument_for(req['inst'])
    start, end = _date(req['start']), _date(req['end'])
    if is_insitu(inst):
        first = max(pd.Timestamp(start), pd.Timestamp(str(inst.start_date)[:8])).to_period('M')
        last = min(pd.Timestamp(end), pd.Timestamp.utcnow().tz_localize(None)).to_period('M')
        return {'chunks': True, 'runs': [[str(m), []] for m in pd.period_range(first, last, freq='M')] if first <= last else []}
    if inst.inst_id == 'prs':
        # PRS: the months that have analyses, newest data on PR2 (238) and older on PR1 (58)
        rows = inst.doquery(
            "SELECT DATE_FORMAT(analysis_datetime, '%%Y-%%m') m, COUNT(*) n FROM hats.analysis "
            f'WHERE inst_num IN ({prs_inst_sql(inst)}) AND analysis_datetime BETWEEN %s AND %s GROUP BY m ORDER BY m',
            [start, end]) or []
        return {'chunks': True, 'runs': [[str(r['m']), []] for r in rows if r['m']]}
    rows = inst.doquery(
        'SELECT run_time, GROUP_CONCAT(DISTINCT run_type_num) types FROM hats.ng_analysis '
        f"WHERE inst_num = {int(inst.inst_num)} AND run_time BETWEEN '{start}' AND '{end}' "
        'GROUP BY run_time ORDER BY run_time') or []
    noted = inst.doquery(
        'SELECT run_time FROM hats.ng_run_notes WHERE inst_num = %s AND run_time BETWEEN %s AND %s '
        "AND notes IS NOT NULL AND TRIM(notes) <> ''", [int(inst.inst_num), start, end]) or []
    return {'runs': [[pd.Timestamp(r['run_time']).strftime('%Y-%m-%d %H:%M:%S'),
                      [int(t) for t in str(r['types']).split(',') if t.strip().lstrip('-').isdigit()]]
                     for r in rows if r['run_time'] is not None],
            'notes': [pd.Timestamp(r['run_time']).strftime('%Y-%m-%d %H:%M:%S') for r in noted]}


def _note_run(req):
    """The instrument and run time of a run-notes request.  In situ entries are months and
    weeks, not GC runs, so they have no notes here (the desktop asks for a GC run first)."""
    inst = instrument_for(req['inst'])
    if by_month(inst):
        raise ValueError('run notes are for flask and tank instruments with GC runs')
    return inst, _date(req['run'])


def op_runnote(req):
    """The notes stored for one run: {'notes': text, 'updated': time or None}."""
    inst, run = _note_run(req)
    rows = inst.doquery('SELECT notes, updated_at FROM hats.ng_run_notes WHERE inst_num = %s AND run_time = %s',
                        [int(inst.inst_num), run]) or []
    r = rows[0] if rows else {}
    return {'notes': r.get('notes') or '',
            'updated': pd.Timestamp(r['updated_at']).strftime('%Y-%m-%d %H:%M') if r.get('updated_at') else None}


def op_runnotesave(req):
    """Store a run's notes (the desktop's Edit Run Notes); empty notes remove the row."""
    _may_write(req)
    inst, run = _note_run(req)
    notes = str(req.get('notes') or '').strip()
    if notes:
        inst.db.doquery('INSERT INTO hats.ng_run_notes (inst_num, run_time, notes) VALUES (%s, %s, %s) '
                        'ON DUPLICATE KEY UPDATE notes = VALUES(notes)', [int(inst.inst_num), run, notes])
    else:
        inst.db.doquery('DELETE FROM hats.ng_run_notes WHERE inst_num = %s AND run_time = %s', [int(inst.inst_num), run])
    _audit(req, f'notes={len(notes)} chars')
    return {'notes': notes}


def _conf_bool(inst, key, fallback=False):
    """An [instrument.<id>] setting from logosdata/logos_data.conf, as the desktop reads it."""
    cfg = configparser.ConfigParser()
    cfg.read(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logosdata', 'logos_data.conf'))
    return cfg.getboolean(f'instrument.{inst.inst_id}', key, fallback=fallback)


def op_runtype(req):
    """Change a run's run type (the desktop's Change Run Type): every ng_analysis row of the run gets the new
    run_type_num.  Only for instruments with change_run_type in logos_data.conf (FE3, BLD1)."""
    _may_write(req)
    inst = instrument_for(req['inst'])
    if is_insitu(inst) or not _conf_bool(inst, 'change_run_type'):
        raise ValueError(f"{req['inst']} runs cannot change run type")
    new = int(req['run_type'])
    if new not in {v for v in inst.RUN_TYPE_MAP.values() if v is not None}:
        raise ValueError(f'unknown run type {new}')
    run = _date(req['run'])
    rows = inst.doquery('SELECT GROUP_CONCAT(DISTINCT run_type_num) types, COUNT(*) n FROM hats.ng_analysis '
                        'WHERE inst_num = %s AND run_time = %s', [int(inst.inst_num), run]) or []
    if not rows or not rows[0]['n']:
        raise ValueError(f'no run at {run}')
    old = str(rows[0]['types'])
    inst.db.doquery('UPDATE hats.ng_analysis SET run_type_num = %s WHERE inst_num = %s AND run_time = %s',
                    [new, int(inst.inst_num), run])
    _audit(req, f'run_type {old} -> {new} ({rows[0]["n"]} rows)')
    return {'run': run, 'run_type': new, 'old': [int(t) for t in old.split(',') if t.strip().lstrip('-').isdigit()],
            'rows': int(rows[0]['n'])}


def _date(text):
    """A date or timestamp from the page, checked, as 'YYYY-MM-DD HH:MM:SS'."""
    return pd.Timestamp(str(text)).strftime('%Y-%m-%d %H:%M:%S')


MONTH_ID = re.compile(r'\d{4}-\d{2}')
WEEK_ID = re.compile(r'\d{4}-\d{2}-\d{2}')
# A span of months (in situ, PRS): 'YYYY-MM..YYYY-MM', both included, the Data view's multi-month selection.
SPAN_ID = re.compile(r'(\d{4}-\d{2})\.\.(\d{4}-\d{2})')
SPAN_MAX_MONTHS = 12
PRS_RECALC_MAX_MONTHS = 3       # Recalc now blocks the service: longer spans are a Load page job


def span_months(run):
    """The months of a run id: 1 for a month, the count for a span (YYYY-MM..YYYY-MM), 0 for anything else."""
    m = SPAN_ID.fullmatch(str(run))
    if m:
        return (pd.Period(m.group(2), freq='M') - pd.Period(m.group(1), freq='M')).n + 1
    return 1 if MONTH_ID.fullmatch(str(run)) else 0


def run_range(inst, run):
    """(start, end) for load_data: a run_time for both ends, or a month's first and last second (in situ, PRS), or a
    span's, YYYY-MM..YYYY-MM (the first month's first second to the last month's last; at most SPAN_MAX_MONTHS)."""
    if by_month(inst):
        m = SPAN_ID.fullmatch(str(run))
        if m:
            n = span_months(run)
            if n < 1:
                raise ValueError(f'bad span {run!r}: the first month is after the last')
            if n > SPAN_MAX_MONTHS:
                raise ValueError(f'{n} months: at most {SPAN_MAX_MONTHS} can be shown at once')
            first, last = pd.Period(m.group(1), freq='M'), pd.Period(m.group(2), freq='M')
        elif MONTH_ID.fullmatch(str(run)):
            first = last = pd.Period(run, freq='M')
        else:
            raise ValueError(f'bad month {run!r}')
        return (first.start_time.strftime('%Y-%m-%d %H:%M:%S'), last.end_time.strftime('%Y-%m-%d %H:%M:%S'))
    run = _date(run)
    return run, run


def is_week(inst, run):
    """True for an in situ cal week (run id YYYY-MM-DD), as opposed to a month (YYYY-MM)."""
    return is_insitu(inst) and WEEK_ID.fullmatch(str(run)) is not None


def _load(req):
    inst = instrument_for(req['inst'])
    if is_week(inst, req['run']):
        # A cal week: the cal and reference ports of the 7 days from the fit's date, as the desktop loads it.
        df = inst.load_cal_week_data(int(req['pnum']), req.get('channel') or None, str(req['run']), detrend=req.get('detrend'))
        if df is None or df.empty:
            return inst, None
        return inst, df.reset_index(drop=True)
    start, end = run_range(inst, req['run'])
    df = inst.load_data(pnum=int(req['pnum']), channel=req.get('channel') or None,
                        start_date=start, end_date=end, verbose=False)
    if df is None or df.empty:
        return inst, None
    df = df.reset_index(drop=True)
    if inst.inst_id == 'prs':
        df = prs_hold_samples(inst, df)
        df = prs_rejected_std_curve(df)
    return inst, df


def prs_rejected_std_curve(df):
    """PRS as loaded: a rejected standard's stored smoothed value is left from before it was rejected (the recalc smooths
    and writes the usable standards only), so the line drawn through it dips to it.  It takes the curve the mole fractions
    use at its time instead: interpolated between the rows just before and after it (usable standards and samples, which
    the view already puts on that curve) of its instrument; its normalized response follows (how far off it is).
    A stored smoothed value of 0 or less is no curve (the view gives samples 0 where it had no usable standard, e.g.
    PFTPA 2025-01-18..02-23, every standard rejected): drawn as none, and a rejected standard next to such a row, or with
    none on one side, gets none either (before 2026-12-09 it was interpolated across the whole gap, and the line ran
    between that ramp and the samples' 0)."""
    if df is None or df.empty or not {'smoothed', 'rejected', 'sample_type', 'inst_num'} <= set(df.columns):
        return df
    t = pd.to_datetime(df['analysis_datetime'], utc=True).dt.tz_localize(None).astype('int64').to_numpy()
    sm = pd.to_numeric(df['smoothed'], errors='coerce')
    sm = sm.where(sm > 0)
    df['smoothed'] = sm
    rej_std = df['sample_type'].eq('std') & (pd.to_numeric(df['rejected'], errors='coerce').fillna(0) != 0)
    inst_nums = pd.to_numeric(df['inst_num'], errors='coerce')
    for inst_num in inst_nums[rej_std].dropna().unique():
        mine = inst_nums == inst_num
        other = (mine & ~rej_std).to_numpy()            # the rows around: their curve, or none
        fix = (mine & rej_std).to_numpy()
        if not other.any() or not fix.any():
            continue
        order = np.argsort(t[other], kind='stable')
        to, so = t[other][order], sm.to_numpy(float)[other][order]
        tf = t[fix]
        i = np.searchsorted(to, tf, side='right')      # the next other row; i - 1 the one before
        ok = (i > 0) & (i < len(to))
        lo, hi = np.clip(i - 1, 0, len(to) - 1), np.clip(i, 0, len(to) - 1)
        ok &= np.isfinite(so[lo]) & np.isfinite(so[hi])
        span = (to[hi] - to[lo]).astype(float)
        w = np.where(span > 0, (tf - to[lo]) / np.where(span > 0, span, 1), 0.0)
        curve = np.where(ok, so[lo] + w * (so[hi] - so[lo]), np.nan)
        idx = df.index[fix]
        df.loc[idx, 'smoothed'] = curve
        df.loc[idx, 'normalized_resp'] = pd.to_numeric(df.loc[idx, 'response'], errors='coerce') / curve
    return df


def prs_hold_samples(inst, df):
    """PRS as loaded: where a segment starts on a sample (an S tag on a tank, flask, burn ...), the samples between the
    standards on either side are drawn as prs_calc_mole_fractions uses them: the earlier standard's smoothed value before
    the tagged sample, the later one's from it.  prs_intermediate_calcs_response_view interpolates straight across (it
    holds only at an S tag on a standard), so the stored line would run diagonally over the break.  Changes smoothed and
    normalized_resp of those samples; mole fractions are as stored."""
    import prs_lowess
    if df is None or df.empty or 'smoothed' not in df.columns:
        return df
    t = pd.to_datetime(df['analysis_datetime'], utc=True).dt.tz_localize(None)
    pnum = int(df['parameter_num'].iloc[0])
    inst_nums = pd.to_numeric(df['inst_num'], errors='coerce')
    for inst_num in sorted({int(n) for n in inst_nums.dropna()}):
        mine = inst_nums == inst_num
        tags = prs_lowess.sample_tags(inst.db, inst_num, t[mine].min() - pd.Timedelta(days=7), t[mine].max(), pnum)
        if tags.empty:
            continue
        sm = pd.to_numeric(df['smoothed'], errors='coerce')
        std = mine & df['sample_type'].eq('std') & (pd.to_numeric(df['rejected'], errors='coerce').fillna(0) == 0) \
            & np.isfinite(sm) & (sm > 0)
        if std.sum() < 2:
            continue
        smp = mine & ~df['sample_type'].eq('std')
        curve, held = prs_lowess.held_curve(t[smp].to_numpy(), t[std].to_numpy(), sm[std].to_numpy(float),
                                            tags['analysis_datetime'].to_numpy())
        idx = df.index[smp][held]
        if len(idx):
            df.loc[idx, 'smoothed'] = curve[held]
            df.loc[idx, 'normalized_resp'] = pd.to_numeric(df.loc[idx, 'response'], errors='coerce') / curve[held]
    return df


def op_load(req):
    """One run of one analyte, as logos_data loads it."""
    t0 = time.time()
    inst, df = _load(req)
    # the reference smoothing summary follows (op_detrend): it is the slowest part
    return _view(inst, df, load_ms=round((time.time() - t0) * 1000))


def op_detrend(req):
    """The reference smoothing summary of a run (None for in situ).  Separate from op_load so the plot need not wait for it."""
    inst = instrument_for(req['inst'])
    if is_insitu(inst) or inst.inst_id == 'prs':        # none for these (detrend_summary): don't load the run for nothing
        return {'detrend': None}
    inst, df = _load(req)
    return {'detrend': detrend_summary(inst, df) if df is not None else None}


def op_smooth(req):
    """The run recalculated with another smoothing method.  A preview: nothing is saved."""
    t0 = time.time()
    # refit: the page asks for the weekly fits refit when the smoothing differs from the stored one (it moves the cal points
    # too); the stored smoothing is shown with the stored fits.
    inst, df = _recalculated(req)
    return _view(inst, df, calc_ms=round((time.time() - t0) * 1000, 1), refit=_refit_wanted(inst, req))       # only an in situ month is refit


class _TagHost(TagCRUDMixin):
    """The tag table reads and writes of logos_data, for one instrument."""

    def __init__(self, instrument):
        self.instrument = instrument


# Tags a person may set by hand (the Sampling and Measurement sections), and the automatic
# ones they may only take off.
_HAND_TAGS = frozenset(t for section, entries in _TAG_LAYOUT if section != 'Automated Tags'
                       for e in entries for t in e[2:] if t)


def _may_write(req, kind='data'):
    """A write needs rw or admin.  kind 'data' (tags, smoothing, saves, notes) also an instrument that is not read only;
    'tags' (PRS tags and recalcs) one that is not read only or is TAG_ONLY_INSTS; 'job' (the Load page's jobs) any."""
    if req.get('role') not in ('rw', 'admin'):
        raise PermissionError(f"{req.get('user') or 'you'} cannot change {req.get('inst')} data")
    cls = PAGE_INSTS.get(req.get('inst'), (None,))[0]
    if kind == 'job' or cls not in READ_ONLY_INSTS or (kind == 'tags' and cls in TAG_ONLY_INSTS):
        return
    raise PermissionError(f"{req['inst']} is read only on this page: its mole fractions are not edited here")


def _audit(req, what):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {req.get('user')} {req['op']} {req.get('inst')} "
          f"pnum={req.get('pnum')} ch={req.get('channel') or ''} run={req.get('run')} {what}", flush=True)


def _check_tag(tag, apply):
    tag = int(tag)
    if tag in _HAND_TAGS or (not apply and tag in _USER_REMOVABLE_AUTO_TAGS):
        return tag
    raise ValueError(f'tag {tag} cannot be {"set" if apply else "removed"} by hand')


def _own_mf_nums(df, wanted, idc):
    """The requested mole fraction rows, which must all be in this run and analyte."""
    have = {int(n) for n in pd.to_numeric(df[idc], errors='coerce').dropna()} if idc in df.columns else set()
    nums = sorted({int(n) for n in wanted or []})
    if not nums or not set(nums) <= have:
        raise ValueError('those points are not in this run; reload and try again')
    return nums


_batches = {}


def batch_for(page_id, inst):
    """The batch object (ie3_batch.IE3_batch / cats_batch.CATS_batch) of an in situ instrument: its update_fits() and
    _upsert_fits() are the weekly refit the batch scripts run, so the page refits exactly as they do."""
    if page_id in _batches and not _db_alive(_batches[page_id]):
        del _batches[page_id]
    if page_id not in _batches:
        cls, site = (ie3_batch.IE3_batch, inst.site) if inst.inst_id == 'ie3' else (cats_batch.CATS_batch, inst.site)
        obj = cls(site=site)
        if DRY_RUN:
            obj.db = DryRunDB(obj.db)
            obj.doquery = obj.db.doquery
        _batches[page_id] = obj
    return _batches[page_id]


def _month_refit(inst, req):
    """The weekly fits of an in situ month recomputed from the data as it stands (tags and smoothing included), each week by
    its own recorded method, as ie3_batch --fits.  The data are read from a week before the month to a week after so the
    weeks at its ends are whole; the fits kept are those of the weeks that overlap the month.  None when there are none."""
    start, end = run_range(inst, req['run'])
    lo, hi = pd.Timestamp(start) - pd.Timedelta(days=6), pd.Timestamp(end)
    b = batch_for(req['inst'], inst)
    fits, scale, ref, ch = b.update_fits(int(req['pnum']), channel=req.get('channel') or None, start_date=lo.strftime('%Y-%m-%d %H:%M:%S'),
                                         end_date=(hi + pd.Timedelta(days=6)).strftime('%Y-%m-%d %H:%M:%S'))
    if fits is None or fits.empty or scale is None:
        return None
    fits = fits[(pd.to_datetime(fits['week_start']) >= lo) & (pd.to_datetime(fits['week_start']) <= hi)]
    return {'fits': fits, 'scale': scale, 'ref': ref, 'ch': ch, 'batch': b} if len(fits) else None


def _refit_table(inst, req, refit):
    """The stored fits with the refit weeks' replaced, in the shape calc_mole_fraction takes (a preview: nothing is written)."""
    base = inst.stored_fits(int(req['pnum']), req.get('channel') or '')
    new = pd.DataFrame({'id': np.nan, 'run_date': pd.to_datetime(refit['fits']['week_start'], utc=True).to_numpy(),
                        'coef0': refit['fits']['intercept'].to_numpy(float), 'coef1': refit['fits']['slope'].to_numpy(float),
                        'unc_fit': refit['fits']['unc_ref_pred'].fillna(0.0).to_numpy(float),
                        'sigma_ref': refit['fits']['sigma_ref_weekly'].fillna(0.0).to_numpy(float)})
    new['run_date'] = pd.to_datetime(new['run_date'], utc=True)
    if not base.empty:
        known = dict(zip(base['run_date'], base['id']))
        new['id'] = new['run_date'].map(known).astype(float)        # a week already stored keeps its row id
        base = base[~base['run_date'].isin(new['run_date'])]
    return pd.concat([base, new], ignore_index=True).sort_values('run_date')


def _store_refit(inst, req):
    """Recompute this in situ month's weekly fits and write them to hats.ng_response (as ie3_batch --fits -i).  How many."""
    refit = _month_refit(inst, req)
    if refit is None:
        return 0
    refit['batch']._upsert_fits(refit['fits'], refit['scale'], refit['ref'], refit['ch'])
    return len(refit['fits'])


def _cal_ports(inst):
    return {inst.CAL1_PORT, inst.CAL2_PORT, inst.STANDARD_PORT_NUM}


def _refit_wanted(inst, req):
    """An in situ month (not a cal week) asked to be recalculated with its weekly fits refit."""
    return bool(req.get('refit')) and is_insitu(inst) and not is_week(inst, req['run'])


def _recalculated(req):
    """The run as it stands in the database, smoothed and with mole fractions recalculated
    in memory (with another smoothing method if asked): what Save would write."""
    if is_read_only(instrument_for(req['inst'])):
        raise ValueError(f"{req['inst']} mole fractions are not recalculated here (they come from its legacy processing chain)")
    inst, df = _load(req)
    if df is None:
        return inst, None
    if is_week(inst, req['run']):
        return inst, df         # a cal week's rows carry no mole fractions to recalculate: the fit is Update Method's
    if req.get('detrend') is not None:
        df['detrend_method_num'] = int(req['detrend'])
    df = inst.norm.merge_smoothed_data(df)
    if req.get('curve'):
        df = _with_curve(inst, df, req)
    if _refit_wanted(inst, req):
        refit = _month_refit(inst, req)
        if refit is not None:
            df = inst.calc_mole_fraction(df, fits=_refit_table(inst, req, refit))
            return inst, df.reset_index(drop=True)
    df = inst.calc_mole_fraction(df)
    return inst, df.reset_index(drop=True)


def _with_curve(inst, df, req):
    """The run's rows carrying another stored curve's coefficients (the desktop's Cal Date picker), for the
    mole fraction calculation.  The curve must be one of this instrument's for this analyte."""
    if inst.inst_id not in POLY_CAL_INSTS:
        raise ValueError(f'{inst.inst_id} has no calibration curves to pick')
    pnum, channel = int(req['pnum']), req.get('channel') or None
    rows = inst.db.doquery('SELECT id, run_date, channel, scale_num, coef0, coef1, coef2, coef3 FROM hats.ng_response WHERE id = %s AND inst_num = %s',
                           [int(req['curve']), int(inst.inst_num)]) or []
    if not rows or int(rows[0]['scale_num']) != int(inst.qurey_return_scale_num(pnum)) or (channel and rows[0]['channel'] != channel):
        raise ValueError('that is not a calibration curve of this analyte')
    r = rows[0]
    df = df.copy()
    df['cal_date'] = pd.Timestamp(r['run_date'])
    for k in ('coef0', 'coef1', 'coef2', 'coef3'):
        df[k] = float(r[k] or 0.0)
    df['ng_response_id'] = int(r['id'])
    return df


def op_calcurves(req):
    """The stored curves around a run (60 days before to 7 after) for the Cal Date picker, and the one the run's
    mole fractions currently use."""
    inst = instrument_for(req['inst'])
    if inst.inst_id not in POLY_CAL_INSTS:
        return {'curves': [], 'current': None}
    inst, df = _load(req)
    if df is None:
        return {'curves': [], 'current': None}
    sel_rt = pd.Timestamp(df['run_time'].iat[0])
    curves = inst.load_calcurves(int(req['pnum']), req.get('channel') or None, sel_rt)
    if curves is None or curves.empty:
        return {'curves': [], 'current': None}
    curves = curves.copy()
    curves['rd'] = pd.to_datetime(curves['run_date'], utc=True, errors='coerce')
    lo, hi = sel_rt - pd.Timedelta(days=60), sel_rt + pd.Timedelta(days=7)
    win = curves[(curves['rd'] >= lo) & (curves['rd'] <= hi)].sort_values('rd')
    cur = None
    if 'ng_response_id' in df.columns:
        v = pd.to_numeric(df['ng_response_id'], errors='coerce').dropna()
        v = v[v != 0]
        cur = int(v.iloc[0]) if len(v) else None
    return {'curves': [{'id': int(r['id']), 'run_date': r['rd'].strftime('%Y-%m-%d %H:%M:%S'), 'flag': int(r['flag']) if pd.notna(r['flag']) else 0}
                       for _, r in win.iterrows()], 'current': cur}



def _view(inst, df, detrend=False, **more):
    if df is None:
        return {'points': None, **more}
    out = {'points': points_json(inst, df, detrend), 'tags': tags_for(inst, df), **more}
    if inst.inst_id == 'prs':
        out['segments'] = prs_segments(inst, df)
    return out


def prs_segments(inst, df):
    """PRS: where this compound's smoothing segments start (its S tags), per instrument, from the one already open at
    the start of the load to the last inside it: [{t, flag, inst, anum, before}], before = opened before the load."""
    if df.empty or not {'parameter_num', 'inst_num', 'analysis_datetime'} <= set(df.columns):
        return []
    pnum = int(df['parameter_num'].iloc[0])
    t = pd.to_datetime(df['analysis_datetime'], errors='coerce')
    out = []
    for inst_num in sorted({int(n) for n in pd.to_numeric(df['inst_num'], errors='coerce').dropna()}):
        mine = pd.to_numeric(df['inst_num'], errors='coerce') == inst_num
        start, end = str(t[mine].min()), str(t[mine].max())
        base = ('SELECT a.num anum, a.analysis_datetime t, td.flag FROM hats.flags_internal fi '
                'JOIN ccgg.tag_dictionary td ON td.num = fi.tag_num JOIN hats.analysis a ON a.num = fi.analysis_num '
                'WHERE td.hats_interpolation = 1 AND fi.parameter_num = %s AND a.inst_num = %s ')
        prior = inst.doquery(base + 'AND a.analysis_datetime < %s ORDER BY a.analysis_datetime DESC LIMIT 1',
                             [pnum, inst_num, start]) or []
        inside = inst.doquery(base + 'AND a.analysis_datetime BETWEEN %s AND %s ORDER BY a.analysis_datetime',
                              [pnum, inst_num, start, end]) or []
        for r, before in [(r, True) for r in prior] + [(r, False) for r in inside]:
            out.append({'t': pd.Timestamp(r['t']).strftime('%Y-%m-%d %H:%M:%S'), 'flag': r['flag'], 'inst': inst_num,
                        'anum': int(r['anum']), 'before': before})
    return out


def op_tag(req):
    """Put a tag on, or take it off, some of the run's points for this analyte.  Written at
    once, as in logos_data; the reply is the run recalculated but not saved."""
    if instrument_for(req['inst']).inst_id == 'prs':
        return prs_op_tag(req)
    _may_write(req)
    apply = bool(req['apply'])
    tag = _check_tag(req['tag'], apply)
    inst, df = _load(req)
    if df is None:
        raise ValueError('no data in that run')
    nums = _own_mf_nums(df, req.get('mf_nums'), id_column(inst))
    host = _TagHost(inst)
    if apply:
        host._insert_tag_for_mf_nums(nums, tag)
    else:
        host._delete_tag_for_mf_nums(nums, tag)
    _audit(req, f"tag={tag} {'on' if apply else 'off'} mf_nums={nums}")
    if req.get('save') and not is_week(inst, req['run']):
        # The page saves on every tag change: the run is recalculated and stored as Save does (in situ refits its weekly
        # fits first), once, with the smoothing and cal curve shown.
        out = op_save(dict(req, op='save'))
        out['saved'] = True
        return out
    if is_insitu(inst) and not is_week(inst, req['run']):
        # a tag on a cal or reference point changes the weekly fits: the recalculation uses them refit
        hit = df.loc[df[id_column(inst)].isin(nums), 'port'].isin(_cal_ports(inst)).any()
        req = dict(req, refit=bool(hit))
    inst, df = _recalculated(req)       # read again: the tag changed which rows are rejected
    return _view(inst, df, detrend=True, unsaved=True, refit=bool(req.get('refit')))


def op_comment(req):
    """Set the comment on every tag of the selected points (empty clears it)."""
    if instrument_for(req['inst']).inst_id == 'prs':
        return prs_op_comment(req)
    _may_write(req)
    inst, df = _load(req)
    if df is None:
        raise ValueError('no data in that run')
    nums = _own_mf_nums(df, req.get('mf_nums'), id_column(inst))
    comment = str(req.get('comment') or '').strip()[:255] or None
    _TagHost(inst)._save_comment_for_mf_nums(nums, comment)
    _audit(req, f'comment={comment!r} mf_nums={nums}')
    return {'tags': tags_for(inst, df)}


def _save(inst, df, pnum, response_id='own'):
    """Write a recalculated run's mole fractions and its calibration rows, as logos_data's Save."""
    if response_id == 'own':
        response_id = None
        if 'ng_response_id' in df.columns:
            val = df['ng_response_id'].iat[0]
            if pd.notna(val) and val != 0:
                response_id = int(val)
    inst.upsert_mole_fractions(df, response_id=response_id)
    inst.upsert_calibrations(df, int(pnum))


def op_save(req):
    """Save this analyte's run: recalculated mole fractions, smoothing method, calibrations."""
    _may_write(req)
    if is_week(instrument_for(req['inst']), req['run']):
        raise ValueError("a calibration week has no mole fractions to save: tags are written at once and Update Method saves the fit")
    inst0 = instrument_for(req['inst'])
    refit_n = None
    if is_insitu(inst0):
        # In situ: the month's weekly fits are recomputed and stored first, from the data as tagged (and with the smoothing
        # chosen, written to the rows first so the refit reads it), then the mole fractions follow from them, as ie3_batch --fits -i.
        if req.get('detrend') is not None:
            inst0, d0 = _load(req)
            if d0 is not None:
                d0['detrend_method_num'] = int(req['detrend'])
                inst0.upsert_mole_fractions(d0)
            req = {k: v for k, v in req.items() if k != 'detrend'}
        refit_n = _store_refit(inst0, req)
    inst, df = _recalculated(req)
    if df is None:
        raise ValueError('no data in that run')
    _save(inst, df, req['pnum'], response_id=int(req['curve']) if req.get('curve') else 'own')
    _audit(req, f"saved {len(df)} rows detrend={req.get('detrend')}" + (f' refit {refit_n} weekly fits' if refit_n is not None else ''))
    out = op_load(req)
    if refit_n is not None:
        out['refit_weeks'] = refit_n
    return out


def op_copyall(req):
    """Copy this session's tag changes to the other analytes of the same injections, then recalculate and save those
    analytes for the run (logos_data's Copy Tags to all Analytes).  analytes: the display names checked on the page (the
    analyte shown and linked ones come along); none sent = every analyte."""
    if instrument_for(req['inst']).inst_id == 'prs':
        return prs_op_copyall(req)
    _may_write(req)
    inst, df = _load(req)
    if df is None:
        raise ValueError('no data in that run')
    in_run = {int(a) for a in pd.to_numeric(df['analysis_num'], errors='coerce').dropna()}

    def pending(d, apply):
        out = {}
        for anum, tags in (d or {}).items():
            if int(anum) in in_run and tags:
                out[int(anum)] = {_check_tag(t, apply) for t in tags}
        return out

    adds, removes = pending(req.get('adds'), True), pending(req.get('removes'), False)
    # the analytes checked on the page (and the one shown); no list = every analyte, as before
    targets = tag_targets(inst, req.get('analytes'), _analyte_name(inst, req.get('pnum'), req.get('channel')))
    inst.update_flags_all_analytes(adds, removes, _pairs_of(targets))
    comment = str(req.get('comment') or '').strip()[:255]
    if comment and adds:
        # The comment the copied tags' source carried goes with them, on the rows that have none yet.
        tag_table, _tag_key, mf_table, _idc = _TagHost(inst)._tag_table_info()
        only, only_params = inst._analyte_filter(_pairs_of(targets), 'm')
        for tag in sorted({t for ts in adds.values() for t in ts}):
            anums = sorted(a for a, ts in adds.items() if tag in ts)
            inst.db.doquery(
                f'UPDATE {tag_table} t JOIN {mf_table} m ON t.{_tag_key} = m.num SET t.comment = %s '
                f"WHERE t.tag_num = %s AND m.analysis_num IN ({','.join(['%s'] * len(anums))}) AND (t.comment IS NULL OR t.comment = '')"
                + only, [comment, tag] + anums + only_params)
    if is_week(inst, req['run']):
        # The cal injections' tags reach the other analytes; each analyte's weekly fit is then recomputed (by the method
        # recorded for the week) and the week's air-port mole fractions recalculated from it.
        week, failed, refit_n = str(req['run']), [], 0
        analytes = analyte_list(inst) if targets is None else targets
        for a in analytes:
            try:
                method = int(inst.get_week_mf_method(a['pnum'], a['channel'], week))
                res = _store_week_fit(inst, a['pnum'], a['channel'], week, method)
                refit_n += 1 if res.get('fit') else 0
                _update_week_mf(inst, a['pnum'], a['channel'], week)
            except Exception as e:
                traceback.print_exc()
                failed.append(f"{a['name']}: {e}")
        _audit(req, f'copied adds={ {k: sorted(v) for k, v in adds.items()} } removes={ {k: sorted(v) for k, v in removes.items()} } '
                    f'(cal week; refit {refit_n} of {len(analytes)} analytes, failed={len(failed)})')
        out = op_load(req)
        out.update(analytes=len(analytes), failed=failed, week=True, refit=refit_n)
        return out
    start, end = run_range(inst, req['run'])
    failed = []
    analytes = analyte_list(inst) if targets is None else targets
    # tags on cal or reference injections change every analyte's weekly fits: refit them before the mole fractions
    refit = is_insitu(inst) and 'analysis_num' in df.columns and 'port' in df.columns and \
        df.loc[pd.to_numeric(df['analysis_num'], errors='coerce').isin(set(adds) | set(removes)), 'port'].isin(_cal_ports(inst)).any()
    for a in analytes:
        try:
            if refit:
                _store_refit(inst, dict(req, pnum=a['pnum'], channel=a['channel']))
            one = inst.load_data(pnum=a['pnum'], channel=a['channel'], start_date=start, end_date=end, verbose=False)
            if one is None or one.empty:
                continue
            one = inst.calc_mole_fraction(one)
            _save(inst, one, a['pnum'], response_id=None)       # as the desktop's copy-to-all saves
        except Exception as e:
            traceback.print_exc()
            failed.append(f"{a['name']}: {e}")
    _audit(req, f'copied adds={ {k: sorted(v) for k, v in adds.items()} } removes={ {k: sorted(v) for k, v in removes.items()} } '
                f'analytes={len(analytes)} failed={len(failed)}')
    out = op_load(req)
    out.update(analytes=len(analytes), failed=failed)
    return out


# ── PRS tagging (DataQC's rules, Perseus_Scripts prs_tags.py) and the Lowess preview (prs_lowess.py) ──

_PRS_USAGE = {}           # {'at': time, 'usage': {tag_num: analyses}}: hand-tag use, refreshed daily (the query takes ~5 s)


def prs_tag_panel(inst):
    """The compact PRS Multi-Tag panel (prs_tags.panel): R/I pairs with their children, the smoothing (S) tags and
    the comment tags apart, and how much each row was used in the last 5 years for the page's Common list."""
    import prs_tags
    if time.time() - _PRS_USAGE.get('at', 0) > 86400:
        try:
            _PRS_USAGE.update(at=time.time(), usage=prs_tags.usage(inst.db))
        except Exception as e:
            print(f'prs tag usage: {e}', flush=True)
            _PRS_USAGE.setdefault('usage', {})
    return prs_tags.panel(prs_tags.tag_list(inst.db), _PRS_USAGE.get('usage'))


def _prs_points(df, wanted):
    """The requested analysis_nums, which must all be points of this load."""
    have = {int(n) for n in pd.to_numeric(df['analysis_num'], errors='coerce').dropna()}
    nums = sorted({int(n) for n in wanted or []})
    if not nums or not set(nums) <= have:
        raise ValueError('those points are not in this month; reload and try again')
    return nums


def prs_preview(inst, df, req):
    """The month with the reference standards' Lowess smoothing recomputed from the S tags and rejections as they are
    now (prs_lowess.py, DataQC's method; an S tag on a sample starts a segment too, as prs_recalc), and the normalized
    responses that follow.  Samples take the recomputed curve interpolated in time between their instrument's standards,
    held at segment starts as the mole fractions use it (prs_lowess.held_curve).
    Mole fractions are left as stored: they change at the next recalc.  Returns (df, standards changed)."""
    import prs_lowess
    start, end = run_range(inst, req['run'])
    pnum = int(req['pnum'])
    df = df.copy()
    t = pd.to_datetime(df['analysis_datetime'], utc=True).dt.tz_localize(None)
    changed = 0
    for inst_num in sorted({int(n) for n in pd.to_numeric(df['inst_num'], errors='coerce').dropna()}):
        std = prs_lowess.fetch_standards(inst.db, inst_num, start, end, pnum, carry_in=True)     # as prs_recalc
        if std.empty:
            continue
        moved = prs_lowess.apply_sample_tags(inst.db, inst_num, std)
        std, _ = prs_lowess.smooth_standards(std)
        breaks = prs_lowess.segment_breaks(std, moved)
        std = std[np.isfinite(std['interp_response'])]
        if std.empty:
            continue
        new = dict(zip(std['analysis_num'].astype(int), std['interp_response']))
        mine = pd.to_numeric(df['inst_num'], errors='coerce') == inst_num
        anum = pd.to_numeric(df['analysis_num'], errors='coerce')
        curve, _ = prs_lowess.held_curve(t[mine].to_numpy(), std['analysis_datetime'].to_numpy(),
                                         std['interp_response'].to_numpy(float), breaks)
        exact = anum[mine].map(new)
        newsm = pd.Series(curve, index=df.index[mine]).where(exact.isna(), exact)
        old = pd.to_numeric(df.loc[mine, 'smoothed'], errors='coerce')
        is_std = df.loc[mine, 'sample_type'].eq('std')
        changed += int(((newsm / old - 1).abs() > 1e-6)[is_std].sum())
        df.loc[mine, 'smoothed'] = newsm
        df.loc[mine, 'normalized_resp'] = pd.to_numeric(df.loc[mine, 'response'], errors='coerce') / newsm
    return df, changed


def _prs_reply(inst, req, smoothing_moved, lead='Tag written.'):
    """The month reloaded (rejections follow at once, through prs_data_view), with the recomputed smoothing when an S
    tag or a standard's tag changed, and a note for the page."""
    inst, df = _load(req)
    if df is None:
        return {'points': None}
    changed = 0
    if smoothing_moved:
        df, changed = prs_preview(inst, df, req)
    out = _view(inst, df)
    out['note'] = (lead + (
        f' The smoothing shown is recomputed from the S tags ({changed} standards change); mole fractions change '
        'when you recalculate (Recalc now).' if changed else '')).strip()
    out['prs_changed'] = changed
    return out


def prs_op_tag(req):
    """A PRS tag on or off the selected points of this compound (hats.flags_internal), then hats.calibrations for tagged
    tank runs, as DataQC's tagger."""
    import prs_tags
    _may_write(req, 'tags')
    inst, df = _load(req)
    if df is None:
        raise ValueError('no data in that month')
    nums = _prs_points(df, req.get('mf_nums'))
    tag, pnum = int(req['tag']), int(req['pnum'])
    if req['apply']:
        n = prs_tags.apply_tag(inst.db, nums, [pnum], tag, req.get('comment'))
    else:
        n = prs_tags.remove_tag(inst.db, nums, [pnum], tag)
    calls = prs_tags.update_calibrations(inst.db, nums, [pnum])
    _audit(req, f"prs tag={tag} {'on' if req['apply'] else 'off'} analyses={nums} rows={n} calibrations={len(calls)}")
    interp = prs_tags.interpolation_tags(inst.db)
    stds = df.loc[pd.to_numeric(df['analysis_num'], errors='coerce').isin(nums), 'sample_type'].eq('std').any()
    return _prs_reply(inst, req, tag in interp or stds)


def prs_op_comment(req):
    """The comment on every tag of the selected points of this compound; an untagged point gets tag 281 (a comment with
    no flag) to hold it, and an empty comment clears them and removes the comment-only tags."""
    import prs_tags
    _may_write(req, 'tags')
    inst, df = _load(req)
    if df is None:
        raise ValueError('no data in that month')
    nums = _prs_points(df, req.get('mf_nums'))
    comment = str(req.get('comment') or '').strip()
    prs_tags.comment_points(inst.db, nums, [int(req['pnum'])], comment)
    _audit(req, f'prs comment={comment!r} analyses={nums}')
    return {'tags': tags_for(inst, df)}


def op_prsrecalc(req):
    """PRS Recalc now: this compound, the month shown, at once (prs_recalc.recalc_period: the fetch procedure, Lowess of
    the standards, prs_calc_mole_fractions; a few seconds a compound), then the month reloaded with what was stored.
    Refused while another PRS recalc holds hats.prs_recalc; every compound stays a Load page job.  The service handles
    one request at a time, so other pages wait while this runs.  With --dry-run it only reports (read only)."""
    import prs_recalc
    inst = instrument_for(req['inst'])
    if inst.inst_id != 'prs':
        raise ValueError('Recalc now is for PRS')
    _may_write(req, 'tags')
    if span_months(req['run']) > PRS_RECALC_MAX_MONTHS:
        raise ValueError(f'Recalc now does at most {PRS_RECALC_MAX_MONTHS} months (it holds up every lds page while it runs): '
                         'queue a Recalculate job on the Load page for longer spans')
    start, end = run_range(inst, req['run'])
    pnum = int(req['pnum'])
    lines, t0 = [], time.time()
    try:
        if DRY_RUN:     # DryRunDB would let the procedure calls through (they use the raw connection): report only
            done = {n: len(prs_recalc.recalc(inst.db, n, start, end, pnum, insert=False, log=lines.append)[0])
                    for n in prs_recalc.instruments_in(inst.db, start, end)}
        else:
            done = prs_recalc.recalc_period(inst.db, start, end, pnum, wait=0, log=lines.append)
    except prs_recalc.Busy as e:
        raise ValueError(str(e))
    secs = time.time() - t0
    _audit(req, f'prs recalc now pnum={pnum} {start}..{end} standards={done} {secs:.1f}s' + (' (dry run)' if DRY_RUN else ''))
    inst, df = _load(req)
    out = _view(inst, df) if df is not None else {'points': None}
    name = lambda ns: ' and '.join(prs_recalc.INSTS.get(n, str(n)) for n in ns)
    did, none = [n for n, k in done.items() if k], [n for n, k in done.items() if not k]
    out['note'] = ((f'Recalculated {name(did)} for {req["run"]} in {secs:.0f} s: smoothing and mole fractions stored.'
                    if did else f'Nothing recalculated for {req["run"]}.')
                   + (f' {name(none)} has no usable standard of this compound: left as it was.' if none else '')
                   if not DRY_RUN else f'Test service: recalc of {name(done) or "no instrument"} reported, nothing written.')
    out['log'] = lines
    return out


def prs_op_copyall(req):
    """Copy this session's tag changes (and the selected points' hand tags) to the PRS compounds checked on the page (every
    compound when none are sent) of the same analyses, as DataQC's tagger with those species ticked.  Only the compounds
    each analysis measured get a tag.  S tags are copied too (each compound's smoothing can differ, so it is the
    user's choice): an S tag replaces any other on the target, and an S tag taken off (Smoothing: None) takes every S tag
    off the targets' points, unless the same points got another S tag."""
    import prs_tags
    _may_write(req, 'tags')
    inst, df = _load(req)
    if df is None:
        raise ValueError('no data in that month')
    in_month = {int(a) for a in pd.to_numeric(df['analysis_num'], errors='coerce').dropna()}
    hand = {t['tag_num'] for t in prs_tags.tag_list(inst.db)}
    interp = prs_tags.interpolation_tags(inst.db)
    targets = tag_targets(inst, req.get('analytes'), _analyte_name(inst, req.get('pnum'), None))
    pnums = sorted({int(p) for p in inst.analytes.values()} if targets is None else {a['pnum'] for a in targets})
    comment = str(req.get('comment') or '').strip() or None

    def by_tag(d):
        out = {}
        for anum, tags in (d or {}).items():
            if int(anum) not in in_month:
                continue
            for t in tags:
                if int(t) not in hand:
                    raise ValueError(f'tag {t} cannot be set by hand')
                out.setdefault(int(t), set()).add(int(anum))
        return out

    adds, removes = by_tag(req.get('adds')), by_tag(req.get('removes'))
    s_added = set().union(*[a for t, a in adds.items() if t in interp])
    touched, s_moved = set(), False
    for tag, anums in removes.items():
        if tag in interp:
            # Smoothing: None on the source: no S tag on the targets either (whichever span they had)
            anums = anums - s_added
            for t in interp:
                if anums:
                    prs_tags.remove_tag(inst.db, anums, pnums, t)
            s_moved = s_moved or bool(anums)
        else:
            prs_tags.remove_tag(inst.db, anums, pnums, tag)
        touched |= anums
    for tag, anums in adds.items():
        # only the compounds each analysis measured; the source's comment where the tag has none
        prs_tags.apply_measured(inst.db, anums, pnums, tag, comment if tag not in interp else None)
        touched |= anums
        s_moved = s_moved or tag in interp
    calls = prs_tags.update_calibrations(inst.db, touched, pnums) if touched else []
    _audit(req, f'prs copied adds={ {k: sorted(v) for k, v in adds.items()} } removes={ {k: sorted(v) for k, v in removes.items()} } '
                f'compounds={len(pnums)} calibrations={len(calls)}')
    out = _prs_reply(inst, req, True, lead='')
    out.update(analytes=len(pnums), failed=[], prs=True, s_moved=s_moved)
    return out

def _finite(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _analyte_name(inst, pnum, channel):
    """The display name of an analyte on a channel ("CFC12 (b)"), or None."""
    for name, n in inst.analytes.items():
        ch = channel_of(name)
        if pnum is not None and int(n) == int(pnum) and (not channel or ch is None or ch == channel):
            return name
    return None


# The GC/MS instruments: a chromatogram holds every ion, on GCwerks channel 0, and the trace shown is the analyte's
# quantitation mass.  logosint does not integrate them.  PRS is PR1 and PR2 together: they share one GCwerks folder,
# Perseus-1 (logos_integ's pr1; /data/Perseus-1 on catsdata, /nfs/hats/Perseus-1 on omi), not Perseus_Instrument.gc_dir
# (/hats/gc/pr1, its export results).
MS_INSTS = ('m4', 'prs')
CHROM_DIRS = {'prs': ('/nfs/hats/Perseus-1', '/hats/Perseus-1', '/data/Perseus-1')}


def chrom_gc_dir(inst):
    """The GCwerks folder an instrument's chromatograms are in, as this machine sees it."""
    for d in CHROM_DIRS.get(inst.inst_id, ()):
        if os.path.isdir(d):
            return d
    if inst.inst_id in CHROM_DIRS:
        raise FileNotFoundError(f"no {inst.inst_id} GCwerks folder here (looked in {', '.join(CHROM_DIRS[inst.inst_id])})")
    gc_dir = str(inst.gc_dir)
    if not os.path.isdir(gc_dir) and os.path.isdir('/nfs' + gc_dir):      # omi mounts /hats under /nfs
        gc_dir = '/nfs' + gc_dir
    return gc_dir


def logosint_peaks(inst, req):
    """The stored logosint integrations of the channel this injection's analyte is on, as
    (this analyte's peak, every peak of the channel), or None where the stored results are
    GCwerks'.  logosint feeds a CATS instrument from hats.ng_integ_source's logosint_from on;
    the peak bounds are in hats.ng_insitu_peak_details and the retention time and height in
    ng_insitu_mole_fractions (what logos_integ.php draws for those runs)."""
    mf_num = req.get('mf_num')
    if inst.inst_id != 'cats' or mf_num is None:
        return None
    src = integ_source.current(int(inst.inst_num), inst.db)
    if not src.logosint:
        return None
    rows = inst.doquery(
        "SELECT m.num, m.parameter_num AS pnum, m.channel AS ch, a.analysis_time, m.retention_time AS rt, m.height AS ht, d.width AS w, "
        "d.start_time AS st, d.start_level AS sl, d.end_time AS et, d.end_level AS el, d.codes, d.source "
        "FROM hats.ng_insitu_mole_fractions m0 "
        "JOIN hats.ng_insitu_analysis a ON a.num = m0.analysis_num "
        "JOIN hats.ng_insitu_mole_fractions m ON m.analysis_num = m0.analysis_num AND m.channel = m0.channel "
        "LEFT JOIN hats.ng_insitu_peak_details d ON d.ng_insitu_mole_fraction_num = m.num "
        "WHERE m0.num = %s", [int(mf_num)]) or []
    if not rows or (src.logosint_from is not None and pd.Timestamp(rows[0]['analysis_time']) < src.logosint_from):
        return None
    peaks, mine = [], None
    for r in rows:
        pk = {k: _finite(r[k]) for k in ('rt', 'ht', 'w', 'st', 'sl', 'et', 'el')}
        if r.get('source') not in (None, 'logosint') or any(pk[k] is None for k in ('st', 'sl', 'et', 'el')):
            pk = None
        else:
            pk.update(codes=r.get('codes'), src='logosint', name=_analyte_name(inst, r.get('pnum'), r.get('ch')))
            peaks.append(pk)
        if int(r['num']) == int(mf_num):
            mine = pk
    # A run logosint has no peak for is drawn without one: GCwerks' would describe a different integration.
    return mine, peaks


def stored_peak(inst, req, gc_dir, channel, path, start_time, analyte, elapsed, signal, mass=None):
    """The stored integration of the analyte in this chromatogram, from the program whose
    results the instrument uses (logosint or GCwerks), in seconds: rt, ht, st, et, the signal's
    level at each end (sl, el), the baseline there (bs, be) and the half-height crossings (wl, wr).
    Returns (that peak or None, every named stored peak on this trace with the same fields)."""
    got = logosint_peaks(inst, req)
    if got is not None:
        peak, others = got
    else:
        runs = gcwerks_run_integrations(gc_dir, path, start_time)
        prefix = _peak_result_analyte_prefix({f'{p.analyte}_start_time' for p in runs}, analyte)
        as_peak = lambda p: {'rt': p.retention_time, 'ht': p.height, 'w': p.width, 'st': p.start_time, 'sl': p.start_level,
                             'et': p.end_time, 'el': p.end_level, 'src': 'gcwerks', 'name': p.analyte}
        others = [as_peak(p) for p in runs]
        peak = next((p for p in others if p['name'] == prefix), None)
        # The GC/MS row holds every ion's peaks; only this trace's own can be fused with it.
        if inst.inst_id in MS_INSTS:
            masses = gcwerks_ms_quantitation_masses(gc_dir)
            norm = lambda v: ''.join(ch for ch in str(v).lower() if ch.isalnum())
            by_name = {norm(k): v for k, v in masses.items()}
            others = [p for p in others if p is peak or (mass is not None and by_name.get(norm(p['name'])) is not None
                                                          and abs(by_name[norm(p['name'])] - mass) < 0.5)]
    # The stored row holds every channel's peaks: keep the ones this channel's peak ids name, within their windows.
    if got is None and inst.inst_id not in MS_INSTS:
        try:
            pid_path = find_gcwerks_peakid_file(gc_dir, channel, start_time)
            windows = read_gcwerks_peak_windows(pid_path) if pid_path else ()
        except (OSError, ValueError):
            windows = ()
        if windows:
            wins = [(_analyte_name_aliases(w.analyte), w.center_seconds, w.width_seconds) for w in windows]
            in_channel = lambda p: p is peak or any(
                _analyte_name_aliases(p['name']) & names and p.get('rt') is not None and abs(p['rt'] - c) <= w / 2 + 10 for names, c, w in wins)
            others = [p for p in others if in_channel(p)]
    # What is on this trace: a peak of another channel or ion has no signal under its crest.
    t, y = np.asarray(elapsed), np.asarray(signal)
    def on_trace(p):
        if p is peak:
            return True
        if any(p.get(k) is None for k in ('rt', 'ht', 'st', 'et', 'sl', 'el')) or not p['ht'] > 0 or not t.size:
            return False
        d = float(np.interp(p['rt'], t, y)) - min(p['sl'], p['el'])
        return 0.3 * p['ht'] <= d <= 1.5 * p['ht'] and t[0] <= p['st'] and p['et'] <= t[-1]
    others = [p for p in others if on_trace(p)]
    run = os.path.basename(str(path))
    for p in others + ([peak] if peak is not None and peak not in others else []):
        # the baseline logosint reports under the peak, else worked out from the neighbours; then its half-height width
        p['bs'], p['be'] = logosint_baseline(inst, p, gc_dir, channel, run) or peak_baseline(p, others, elapsed, signal)
        p['wl'], p['wr'] = half_height_crossings(p, elapsed, signal)
    return peak, others


def peak_baseline(peak, others, t, y):
    """The baseline level at a peak's start and end.

    The stored start and end levels are the signal's at those times.  That is the baseline at a
    resolved end, but not at a valley shared with a fused neighbour or a shoulder (the baseline
    runs on under it, and the area is cut by a vertical drop to it) nor under a horizontal
    baseline (FH, BH, MH).  Under each crest the baseline is the signal less the stored height, so
    the line is checked against those points: the peaks joined by shared boundaries keep the line
    between the group's outer ends when it passes through them; otherwise an end above the line
    from the other end through the crests is a valley, and that line is the baseline.  As
    fusedBaselines() in omi logos_integ.js, with the group's own valleys given their drop too.
    The stored height is only good to a few percent of the crest, so smaller drops are missed:
    logosint_baseline() is tried first and this is the fallback (and the GC/MS's only source)."""
    usable = lambda p: (p.get('rt') is not None and p.get('ht') is not None and p['ht'] > 0 and p['st'] < p['rt'] < p['et'])
    bs, be = peak['sl'], peak['el']
    if not usable(peak) or len(t) < 2:
        return bs, be
    pool = sorted((p for p in others if usable(p) and p is not peak), key=lambda p: p['st'])
    group = [peak]
    grew = True
    while grew:
        grew = False
        for p in pool:
            if p in group:
                continue
            if abs(p['et'] - group[0]['st']) < 0.05:
                group.insert(0, p); grew = True
            elif abs(p['st'] - group[-1]['et']) < 0.05:
                group.append(p); grew = True
    level = lambda x: float(np.interp(x, t, y))
    pts = [(p['rt'], level(p['rt']) - p['ht'], 0.03 * p['ht']) for p in group]
    A = (group[0]['st'], group[0]['sl'], 0.03 * group[0]['ht'])
    B = (group[-1]['et'], group[-1]['el'], 0.03 * group[-1]['ht'])

    def through(P, Q):
        return lambda x: P[1] + (Q[1] - P[1]) * (x - P[0]) / ((Q[0] - P[0]) or 1.0)

    def anchored(P):
        num = sum((q[0] - P[0]) * (q[1] - P[1]) for q in pts)
        den = sum((q[0] - P[0]) ** 2 for q in pts)
        m = num / den if den else 0.0
        return lambda x: P[1] + m * (x - P[0])

    ab = through(A, B)
    if all(abs(q[1] - ab(q[0])) <= q[2] for q in pts):
        line = ab
    else:
        from_a, from_b = anchored(A), anchored(B)
        b_valley = B[1] - from_a(B[0]) > B[2]
        a_valley = A[1] - from_b(A[0]) > A[2]
        if b_valley and not a_valley:
            line = from_a
        elif a_valley and not b_valley:
            line = from_b
        elif a_valley and b_valley and len(pts) >= 2:
            line = through(pts[0], pts[-1])
        else:
            return bs, be
    return float(line(peak['st'])), float(line(peak['et']))


LOGOSINT = next((p for p in ('/hats/gc/logosint/logosint', '/nfs/hats/gc/logosint/logosint') if os.path.isfile(p)), None)


_li_cache = {}


def logosint_run(inst, peak_src, gc_dir, channel, run):
    """logosint's integration of one run (its `peaks` output as a dict), or None; the last run is kept,
    as every peak of a chromatogram asks for it.  peak_src is 'logosint' or 'gcwerks': the parameter set."""
    if LOGOSINT is None or inst.inst_id in MS_INSTS:
        return None
    key = (peak_src, gc_dir, int(channel), run, int(inst.inst_num))
    if key not in _li_cache:
        try:
            done = subprocess.run([LOGOSINT, 'peaks', '--dir', gc_dir, '--channel', str(int(channel)), '--run', run,
                                   '--inst', str(int(inst.inst_num)), '--set', peak_src],
                                  capture_output=True, text=True, timeout=20, cwd='/tmp')
            res = json.loads(done.stdout) if done.returncode == 0 else None
        except (OSError, ValueError, subprocess.SubprocessError):
            res = None
        _li_cache.clear()
        _li_cache[key] = res if isinstance(res, dict) else None
    return _li_cache[key]


def logosint_baseline(inst, peak, gc_dir, channel, run):
    """The baseline at a stored peak's start and end as logosint integrates the run, or None.

    The result tables keep only the signal's level at each end; logosint also reports the
    baseline there, for named and unnamed peaks alike.  It is run on the chromatogram with the
    parameter set behind the stored results (logosint's own, or its copy of GCwerks' for
    GCwerks results, as logos_integ.php does for unnamed peaks), and its peak is used when it
    is the stored one (the crest within a quarter width and each end within 2 s: GCwerks and
    logosint can put an end a few points apart).  As gwBaselines() in omi logos_integ.js.
    None for the GC/MS, which logosint does not integrate, and on any failure."""
    res = logosint_run(inst, 'logosint' if peak.get('src') == 'logosint' else 'gcwerks', gc_dir, channel, run)
    if res is None:
        return None
    rows = list((res.get('peaks') or {}).values()) + list(res.get('unnamed') or [])
    rt, w = peak.get('rt'), peak.get('w') or 0.0
    for r in rows:
        if len(r) <= 10 or abs(r[5] - peak['st']) > 2 or abs(r[7] - peak['et']) > 2:
            continue
        if rt is not None and abs(r[0] - rt) > max(1.0, 0.25 * w):
            continue
        bs = r[9] if r[9] is not None else r[6]
        be = r[10] if r[10] is not None else r[8]
        # An end logosint has off the baseline takes the level of its baseline line at the stored time.
        line = lambda x: bs + (be - bs) * (x - r[5]) / ((r[7] - r[5]) or 1.0)
        eps = 1e-4 * max(1.0, peak.get('ht') or 0.0)
        return (float(line(peak['st'])) if abs(bs - r[6]) > eps else peak['sl'],
                float(line(peak['et'])) if abs(be - r[8]) > eps else peak['el'])
    return None


def half_height_crossings(peak, t, y):
    """Where the signal crosses half height on each side of the crest, above the baseline, as
    GCwerks draws the width; (None, None) when they can't be found or don't match the stored width."""
    none = (None, None)
    if peak.get('rt') is None or not peak.get('ht') or peak['ht'] <= 0 or not peak['et'] > peak['st']:
        return none
    st, et, bs, be, ht = peak['st'], peak['et'], peak['bs'], peak['be'], peak['ht']
    above = y - (bs + (be - bs) * (t - st) / (et - st)) - ht / 2.0
    k = int(np.clip(np.searchsorted(t, peak['rt']), 0, len(t) - 1))
    if k > 0 and above[k] <= 0 < above[k - 1]:
        k -= 1
    if above[k] <= 0:
        return none
    i = j = k
    while i > 0 and t[i] > st and above[i] > 0:
        i -= 1
    while j < len(t) - 1 and t[j] < et and above[j] > 0:
        j += 1
    if above[i] > 0 or above[j] > 0:
        return none
    cross = lambda a, b: float(t[a] + (t[b] - t[a]) * above[a] / ((above[a] - above[b]) or 1.0))
    wl, wr = cross(i, i + 1), cross(j, j - 1)
    w = peak.get('w')
    if w and w > 0 and abs(wr - wl - w) > 0.25 * w:
        return none
    return wl, wr


def chrom_peaks(inst, named, mine, gc_dir, channel, path, elapsed, signal):
    """Every integrated peak on the trace for the page to mark, times in minutes: the named stored
    peaks (the clicked analyte's flagged) and, where logosint can run on the file, the unnamed ones
    it finds with the parameter set behind the stored results."""
    out = []
    for p in named:
        if p.get('bs') is None:
            continue
        out.append({'name': p.get('name'), 'mine': p is mine, 'rt': p['rt'] / 60.0, 'ht': p['ht'], 'st': p['st'] / 60.0, 'et': p['et'] / 60.0,
                    'bs': p['bs'], 'be': p['be'], 'sl': p['sl'], 'el': p['el'],
                    'wl': p['wl'] / 60.0 if p.get('wl') is not None else None, 'wr': p['wr'] / 60.0 if p.get('wr') is not None else None})
    src = (mine or (named[0] if named else {})).get('src') or ('gcwerks' if inst.inst_id != 'cats' else 'logosint')
    res = logosint_run(inst, src, gc_dir, channel, os.path.basename(str(path)))
    for r in (res or {}).get('unnamed') or []:
        if len(r) <= 10 or r[0] is None or r[5] is None or r[7] is None or not (r[2] or 0) > 0:
            continue
        if any(abs(r[0] / 60.0 - o['rt']) < 1.0 / 60 for o in out):
            continue
        bs, be = (r[9] if r[9] is not None else r[6]), (r[10] if r[10] is not None else r[8])
        out.append({'name': None, 'mine': False, 'rt': r[0] / 60.0, 'ht': r[2], 'st': r[5] / 60.0, 'et': r[7] / 60.0,
                    'bs': bs, 'be': be, 'sl': r[6], 'el': r[8], 'wl': None, 'wr': None})
    return out


def op_chrom(req):
    """The chromatogram behind an injection, as logos_data's Chrom View shows it: the trace
    (the analyte's quantitation ion on the GC/MS), the peak window, GCwerks' integration
    baseline and the limits that frame the peak.  c and f name it for logos_integ."""
    inst = instrument_for(req['inst'])
    # PRS rows have no channel (one GC/MS channel, as M4's)
    channel = 0 if inst.inst_id == 'prs' else gcwerks_channel_number(inst.inst_id, req.get('channel'), getattr(inst, 'site', ''))
    gc_dir = chrom_gc_dir(inst)
    path = find_gcwerks_chromatogram(gc_dir, _date(req['t']), channel)
    out = {'c': channel, 'f': os.path.basename(str(path))}
    if not req.get('data'):
        return out
    analyte = str(req.get('analyte') or '')
    mass = None
    if inst.inst_id in MS_INSTS:
        chrom = read_gcwerks_ms_chromatogram(path)
        window = gcwerks_peak_window(gc_dir, channel, chrom.start_time, analyte)
        mass = window.mass if window is not None else None
        if mass is None:
            mass = gcwerks_ms_quantitation_mass(gc_dir, analyte)
        if req.get('mass') is not None:
            mass = float(req['mass'])
        trace = chrom.trace_for_mass(float(mass) if mass is not None else 0.0)
        elapsed, signal, mass = trace.elapsed_seconds, trace.signal, float(trace.mass)
        out['masses'] = [float(m) for m in chrom.masses]
        out['ylabel'] = 'Ion signal (counts)'
    else:
        chrom = read_gcwerks_chromatogram(path)
        window = gcwerks_peak_window(gc_dir, channel, chrom.start_time, analyte)
        signal = chrom.signal
        elapsed = chrom.elapsed_seconds if chrom.elapsed_seconds is not None else (
            np.arange(signal.size) / chrom.sample_rate + chrom.inject_time_offset)
        out['ylabel'] = 'Signal'
    elapsed = np.asarray(elapsed, dtype=float)
    signal = np.asarray(signal, dtype=float)
    try:
        peak, named = stored_peak(inst, req, gc_dir, channel, path, chrom.start_time, analyte, elapsed, signal, mass)
    except (OSError, ValueError):        # an absent or older result table: the trace is still worth showing
        peak, named = None, []
    integ = peak and GCWerksPeakIntegration(analyte, peak['st'], peak['sl'], peak['et'], peak['el'], path)
    out.update(start=f'{chrom.start_time:%Y-%m-%d %H:%M} UTC', mass=mass,
               x=[round(float(v) / 60.0, 5) for v in elapsed], y=[float(v) for v in signal])
    if window is not None:
        out['window'] = [window.center_seconds / 60.0, window.width_seconds / 60.0]
    if integ is not None:
        # x, y: the baseline as integrated.  sl, el: the signal's level at each end, which is off the
        # baseline at a fused (shoulder) or horizontal-baseline end: the page joins the two with a drop line.
        out['integ'] = {'x': [peak['st'] / 60.0, peak['et'] / 60.0], 'y': [peak['bs'], peak['be']],
                        'sl': peak['sl'], 'el': peak['el'], 'src': peak['src'], 'codes': peak.get('codes')}
        if peak.get('rt') and peak.get('ht') and peak['ht'] > 0:
            out['integ'].update(rt=peak['rt'] / 60.0, ht=peak['ht'])
            if peak.get('wl') is not None:
                out['integ'].update(wl=peak['wl'] / 60.0, wr=peak['wr'] / 60.0)
    out['peaks'] = chrom_peaks(inst, named, peak, gc_dir, channel, path, elapsed, signal)
    focus = gcwerks_focus_limits(elapsed, signal, window, integ)
    if focus is not None:
        out['focus'] = {'x': [focus[0][0] / 60.0, focus[0][1] / 60.0], 'y': [float(focus[1][0]), float(focus[1][1])]}
    return out


# ── Calibration curves (FE3, BLD1): a polynomial per calibration run, in hats.ng_response ──

POLY_CAL_INSTS = ('fe3', 'bld1')


def _fill_cal_mf(inst, run, pnum):
    """run['cal_mf'] = each row's tank's assigned value (instrument.cal_mf_for, shared with logos_data)."""
    run['cal_mf'] = inst.cal_mf_for(run, pnum)
    return run


def _poly_degree(c3, c2, c1):
    nz = lambda v: abs(float(np.nan_to_num(pd.to_numeric(v, errors='coerce')))) > 1e-12
    return 3 if nz(c3) else 2 if nz(c2) else 1 if nz(c1) else None


def _cal_state(req):
    """Everything the Calibration view and its save share: the run with its tanks' assigned values, the
    stored curves around it, the fit at the chosen degree and the stored curve for this run if there is one."""
    inst = instrument_for(req['inst'])
    if inst.inst_id not in POLY_CAL_INSTS:
        raise ValueError(f'{inst.inst_id} has no calibration curves here')
    inst, df = _load(req)
    if df is None:
        raise ValueError('no data in that run')
    pnum, channel = int(req['pnum']), req.get('channel') or None
    run = _fill_cal_mf(inst, df, pnum)
    if not run['port'].eq(inst.STANDARD_PORT_NUM).any():
        raise ValueError(f'no reference tank (port {inst.STANDARD_PORT_NUM}) in this run')
    sel_rt = run['run_time'].iat[0]
    curves = inst.load_calcurves(pnum, channel, sel_rt)
    if curves is None or curves.empty:
        curves = pd.DataFrame(columns=['id', 'run_date', 'serial_number', 'coef3', 'coef2', 'coef1', 'coef0', 'function', 'flag'])
    curves = curves.copy()
    curves['run_time'] = pd.to_datetime(curves['run_date'], utc=True, errors='coerce')
    mine = curves.loc[curves['run_time'] == sel_rt]
    stored = mine.iloc[0] if not mine.empty else None
    stored_deg = _poly_degree(stored['coef3'], stored['coef2'], stored['coef1']) if stored is not None else None
    degree = int(req['degree']) if req.get('degree') else (stored_deg or 2)
    if degree not in (1, 2, 3):
        raise ValueError('the fit degree is 1, 2 or 3')
    new = inst._fit_row_for_current_run(run, order=degree)
    if new is None:
        raise ValueError('could not generate a calibration fit: not enough valid calibration points')
    return inst, run, curves, stored, stored_deg, degree, new, sel_rt


def op_cal(req):
    """The Calibration view of one run: its points against the tanks' assigned values, the stored curve,
    the fit at the chosen degree (the stored curve's on first display), other curves nearby and the reference's
    estimate.  Read only."""
    inst, run, curves, stored, stored_deg, degree, new, sel_rt = _cal_state(req)
    ref_rows = run.loc[run['port'].eq(inst.STANDARD_PORT_NUM) & (run['rejected'].fillna(0).astype(int) != 1)]
    c = [new['coef0'], new['coef1'], new['coef2'], new['coef3']]
    ref_mf = pd.Series([inst.invert_poly_to_mf(y, *c, mf_min=-20.0, mf_max=3000) for y in ref_rows['normalized_resp']], dtype=float)
    ref_mean, ref_sd = ref_mf.mean(), ref_mf.std()
    run = run.copy()
    ref_ports = run['port'].eq(inst.STANDARD_PORT_NUM)
    run.loc[ref_ports, 'cal_mf'] = run.loc[ref_ports, 'cal_mf'].fillna(ref_mean)
    ok = run[['cal_mf', 'normalized_resp']].notna().all(axis=1)
    pts = run.loc[ok].reset_index(drop=True)
    resid = pts['normalized_resp'].astype(float).to_numpy() - np.polyval([new['coef3'], new['coef2'], new['coef1'], new['coef0']], pts['cal_mf'].astype(float).to_numpy())
    try:
        scale = int(np.nanmin(run['cal_scale_num']))
    except (TypeError, ValueError):
        scale = None
    curve = lambda r: {'id': None if pd.isna(r.get('id')) else int(r['id']), 'run_date': pd.Timestamp(r['run_date']).strftime('%Y-%m-%d %H:%M:%S'),
                       'coefs': [_finite(r['coef0']) or 0.0, _finite(r['coef1']) or 0.0, _finite(r['coef2']) or 0.0, _finite(r['coef3']) or 0.0],
                       'flag': int(r['flag']) if pd.notna(r.get('flag')) else 0, 'serial': None if pd.isna(r.get('serial_number')) else str(r['serial_number'])}
    others = [curve(r) for _, r in curves.sort_values('run_date', ascending=False).head(7).iterrows() if r['run_time'] != sel_rt][:6]
    P = {'x': _column(pts['cal_mf'], 'num'), 'y': _column(pts['normalized_resp'], 'num'), 'resid': [_finite(v) for v in resid],
         'rej': _column(pts['rejected'], 'num'), 'port': _column(pts['port'], 'num'), 't': _column(pts['analysis_datetime'], 'time'),
         'pidx': _column(pts['port_idx'], 'num'), 'plabel': _column(pts['port_label'], 'str'), 'pcolor': _column(pts['port_color'], 'color'),
         'pmarker': _column(pts['port_marker'], 'str'), 'port_info': _column(pts['port_info'], 'str')}
    return {'points': P, 'degree': degree, 'stored_degree': stored_deg, 'exists': stored is not None, 'scale': scale,
            'stored': curve(stored) if stored is not None else None,
            'new': {'coefs': [float(new['coef0']), float(new['coef1']), float(new['coef2']), float(new['coef3'])], 'serial': str(new['serial_number'])},
            'others': others, 'run': sel_rt.strftime('%Y-%m-%d %H:%M:%S'),
            'ref': {'mf': _finite(ref_mean), 'mf_sd': _finite(ref_sd), 'resp': _finite(ref_rows['normalized_resp'].mean()), 'resp_sd': _finite(ref_rows['normalized_resp'].std()),
                    'port': int(inst.STANDARD_PORT_NUM)}}


def _recalc_dependents(inst, response_id, pnum, channel):
    """Recalculate every run whose mole fractions use this curve and write them back, as logos_data does after a save."""
    rows = inst.db.doquery('SELECT DISTINCT a.run_time FROM hats.ng_mole_fractions mf JOIN hats.ng_analysis a ON mf.analysis_num = a.num '
                           f'WHERE mf.ng_response_id = {int(response_id)}') or []
    n = 0
    for r in rows:
        rt = pd.Timestamp(r['run_time'])
        t0, t1 = (rt - pd.Timedelta(seconds=1)).strftime('%Y-%m-%d %H:%M:%S'), (rt + pd.Timedelta(seconds=1)).strftime('%Y-%m-%d %H:%M:%S')
        df = inst.load_data(pnum=pnum, channel=channel, start_date=t0, end_date=t1, verbose=False)
        if df is None or df.empty:
            continue
        df = inst.calc_mole_fraction(df)
        if 'ng_response_id' in df.columns:
            sub = df[df['ng_response_id'].fillna(-1).astype(int) == int(response_id)]
            if not sub.empty:
                inst.upsert_mole_fractions(sub, response_id=response_id)
                inst.upsert_calibrations(sub, pnum)
                n += 1
    return n


def op_calsave(req):
    """Save this run's curve to hats.ng_response (the fit at the chosen degree, as the view shows it), or set
    its flag, then recalculate the runs that use it.  Needs rw or admin."""
    _may_write(req)
    inst, run, curves, stored, stored_deg, degree, new, sel_rt = _cal_state(req)
    pnum, channel = int(req['pnum']), req.get('channel') or None
    payload = dict(new)
    flag = int(req['flag']) if req.get('flag') is not None else (int(stored['flag']) if stored is not None and pd.notna(stored['flag']) else 0)
    if flag not in (0, 1):
        raise ValueError('flag is 0 or 1')
    payload['flag'] = flag
    if req.get('flag') is not None and stored is not None and not req.get('degree'):
        # A flag change keeps the stored curve as it is.
        for k in ('coef0', 'coef1', 'coef2', 'coef3'):
            payload[k] = float(stored[k])
    fields = ['scale_num', 'inst_num', 'site', 'run_date', 'channel', 'coef0', 'coef1', 'coef2', 'coef3', 'flag', 'function', 'serial_number']
    sql = ('INSERT INTO ng_response (scale_num, inst_num, site, run_date, channel, coef0, coef1, coef2, coef3, flag, function, serial_number) '
           'VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON DUPLICATE KEY UPDATE channel = VALUES(channel), site = VALUES(site), '
           'scale_num = VALUES(scale_num), coef0 = VALUES(coef0), coef1 = VALUES(coef1), coef2 = VALUES(coef2), coef3 = VALUES(coef3), '
           'flag = VALUES(flag), function = VALUES(function), serial_number = VALUES(serial_number)')
    _audit(req, f"cal save degree={degree} flag={flag} coefs={[payload[k] for k in ('coef0', 'coef1', 'coef2', 'coef3')]}")
    inst.db.doquery(sql, [payload.get(c) for c in fields])
    recalculated = None
    if stored is not None and pd.notna(stored['id']):
        recalculated = _recalc_dependents(inst, int(stored['id']), pnum, channel)
    return {'saved': True, 'recalculated': recalculated}


# ── Weekly calibration fits (IE3, CATS): one fit per week, a method per week (ref, cal12, cal1, cal2) ──

WEEK_CAL_INSTS = ('ie3', 'cats')


def _week_inst(req):
    inst = instrument_for(req['inst'])
    if inst.inst_id not in WEEK_CAL_INSTS:
        raise ValueError(f'{inst.inst_id} has no weekly calibration fits')
    return inst


def op_calweeks(req):
    """The dates of the stored weekly fits of one analyte in a date range, for the run list's (Cal) entries."""
    inst = _week_inst(req)
    dates = inst.query_cal_run_dates(int(req['pnum']), req.get('channel') or None, _date(req['start']), _date(req['end']))
    return {'weeks': [d.split(' ')[0] for d in dates]}


def _week_start(run):
    if not WEEK_ID.fullmatch(str(run)):
        raise ValueError(f'bad cal week {run!r}')
    return str(run)


def op_calweek(req):
    """The weekly Calibration view of one analyte: the cal and reference tanks' normalized responses against their
    assigned values, the fit for a method (the week's recorded one if none is asked for), the reference's predicted
    value and the nearby stored fits.  As logos_data's IE3 calibration plot.  Read only."""
    inst = _week_inst(req)
    pnum, channel, week = int(req['pnum']), req.get('channel') or None, _week_start(req['run'])
    if not cal_week.IE3_CAL_AVAILABLE:
        raise ValueError('the cal-fit code (ie3_cal_test) is not available')
    data = inst.load_cal_week_data(pnum, channel, week, detrend=req.get('detrend'))
    if data is None or data.empty:
        raise ValueError('no calibration data in that week')
    recorded = int(inst.get_week_mf_method(pnum, channel, week))
    method = int(req['method']) if req.get('method') else recorded
    if method not in inst.MF_METHOD_LABELS:
        raise ValueError('unknown calibration method')
    label = inst.MF_METHOD_LABELS[method]
    unflagged = data[data['rejected'].fillna(0).astype(int) == 0]

    coefs, weekly = {}, None
    if not unflagged.empty:
        cal_ports = tuple(sorted({inst.CAL1_PORT, inst.CAL2_PORT, inst.STANDARD_PORT_NUM}))
        periods = cal_week._ie3_weekly_tank_data(inst, unflagged, cal_ports)
        if not periods.empty:
            period_start = periods['week_start'].max()
            weekly = periods.loc[periods['week_start'] == period_start]
            coefs = cal_week.tank_coefs_for_run(inst, weekly, pnum)
            unflagged = unflagged[unflagged['analysis_datetime'] >= pd.Timestamp(period_start).tz_localize('UTC')]

    ports = list(dict.fromkeys([inst.CAL2_PORT, inst.STANDARD_PORT_NUM, inst.CAL1_PORT]))
    role = {}
    for port in ports:
        r = [n for n, hit in (('cal2', port == inst.CAL2_PORT), ('ref', port == inst.STANDARD_PORT_NUM), ('cal1', port == inst.CAL1_PORT)) if hit]
        role[port] = '/'.join(r)
    raw, tanks, xvals = [], [], []
    resp = pd.to_numeric(unflagged['normalized_resp'], errors='coerce')
    for port in ports:
        grp = unflagged[unflagged['port'] == port]
        assigned = cal_week.tank_assigned(inst, port, pnum, coefs, week)
        if grp.empty:
            continue
        vals = resp.loc[grp.index].dropna()
        if assigned is not None:
            raw.append({'port': int(port), 'x': [round(float(v), 8) for v in vals], 'y': float(assigned)})
        mean, std = grp['normalized_resp'].mean(), grp['normalized_resp'].std()
        raw_label = str(grp['port_label'].iat[0]) if 'port_label' in grp.columns else f'Port {port}'
        serial = raw_label.split(' (')[0]
        tanks.append({'port': int(port), 'role': role[port], 'label': f'{serial} ({role[port]}, {int(port)})' if role[port] else raw_label,
                      'mean': _finite(mean), 'sd': _finite(std), 'n': int(len(grp)), 'assigned': _finite(assigned) if assigned is not None else None,
                      'unc': _finite(cal_week.tank_unc(inst, port, pnum, coefs, week))})
        if assigned is not None and pd.notna(mean):
            xvals.append(float(mean))

    slope = intercept = None
    fit_row = None
    note = None
    if not inst.uses_ng_response_fit(method):
        c0 = inst.ref_tank_coef0(pnum, when=week)
        if c0 is not None:
            slope, intercept = float(c0), 0.0
        else:
            note = 'no ref-tank coef0 available'
    else:
        fit_row, _c = cal_week.week_fit(inst, unflagged, pnum, method, weekly=weekly, coefs=coefs)
        if fit_row is not None:
            slope, intercept = float(fit_row['slope']), float(fit_row['intercept'])
        else:
            note = 'no fit: insufficient cal data'

    ref = None
    ref_grp = unflagged[unflagged['port'] == inst.STANDARD_PORT_NUM]
    if slope is not None and inst.uses_ng_response_fit(method) and not ref_grp.empty:
        ref_x = float(ref_grp['normalized_resp'].mean())
        ref_y = slope * ref_x + intercept
        force_zero, _single = inst.fit_params_for_method(method)
        pred_unc = cal_week.ref_pred_unc(fit_row, ref_x, force_zero)
        ref_assigned = cal_week.tank_assigned(inst, inst.STANDARD_PORT_NUM, pnum, coefs, week)
        diff_unc = None
        if ref_assigned is not None:
            ru = cal_week.tank_unc(inst, inst.STANDARD_PORT_NUM, pnum, coefs, week)
            if pred_unc is not None or ru is not None:
                diff_unc = float(np.hypot(pred_unc or 0.0, ru or 0.0))
        ref = {'x': ref_x, 'y': ref_y, 'pred_unc': _finite(pred_unc) if pred_unc is not None else None,
               'diff': _finite(ref_y - ref_assigned) if ref_assigned is not None else None, 'diff_unc': _finite(diff_unc) if diff_unc is not None else None}

    others = []
    if slope is not None and inst.uses_ng_response_fit(method):
        nb = inst.nearby_response_fits(pnum, channel, week, n=5)
        others = [{'slope': float(r['coef1']), 'intercept': float(r['coef0']), 'date': pd.Timestamp(r['run_date']).strftime('%Y-%m-%d')} for _, r in nb.iterrows()]

    # The fit stored for this week, to show next to the one recomputed here.
    stored = None
    sc = inst.db.doquery('SELECT idx FROM reftank.scales WHERE parameter_num = %s AND current = 1', [pnum])
    if sc:
        st = inst.db.doquery('SELECT run_date, coef0, coef1 FROM hats.ng_response WHERE inst_num = %s AND site = %s AND channel = %s AND scale_num = %s '
                             'AND DATE(run_date) = %s ORDER BY run_date DESC LIMIT 1', [int(inst.inst_num), inst.site, channel or '', int(sc[0]['idx']), week])
        if st:
            stored = {'date': pd.Timestamp(st[0]['run_date']).strftime('%Y-%m-%d %H:%M:%S'), 'slope': _finite(st[0]['coef1']), 'intercept': _finite(st[0]['coef0'])}
    return {'week': week, 'method': method, 'method_label': label, 'recorded_method': recorded, 'methods': {str(k): v for k, v in inst.MF_METHOD_LABELS.items()},
            'raw': raw, 'tanks': tanks, 'slope': slope, 'intercept': intercept, 'note': note, 'ref': ref, 'others': others, 'stored': stored,
            'xmin': min(xvals) if xvals else None, 'xmax': max(xvals) if xvals else None,
            'site': inst.site, 'inst_id': inst.inst_id, 'n': int(len(unflagged))}


def _store_week_fit(inst, pnum, channel, week, method, detrend=None):
    """Record a week's calibration method, store the smoothing tried (if any) with its cal rows, and for a fit method recompute
    the week's fit from the unrejected cal and reference points and write it to hats.ng_response (logos_data's _ie3_cal_save)."""
    inst.set_week_mf_method(pnum, channel, week, method)
    data = inst.load_cal_week_data(pnum, channel, week, detrend=detrend)
    if detrend is not None and data is not None and not data.empty:
        inst.upsert_mole_fractions(data)        # the smoothing tried is the one stored with the week's cal rows, as logos_data's Update Method
    if not inst.uses_ng_response_fit(method):
        return {'saved': True, 'fit': None, 'note': 'method recorded; ref-tank scaling stores no fit'}
    unflagged = data[data['rejected'].fillna(0).astype(int) == 0].copy() if data is not None and not data.empty else pd.DataFrame()
    if unflagged.empty:
        return {'saved': True, 'fit': None, 'note': 'no unflagged cal data; the fit was not recomputed'}
    row, coefs = cal_week.week_fit(inst, unflagged, pnum, method)
    if row is None:
        return {'saved': True, 'fit': None, 'note': 'no scale assignments for the cal tanks' if not coefs else 'could not compute the fit: check the cal tank coverage'}
    start = row['week_start']
    ref_raw = unflagged[(unflagged['port'] == inst.STANDARD_PORT_NUM) & (unflagged['analysis_datetime'] >= pd.Timestamp(start).tz_localize('UTC'))]
    sigma_ref = float(ref_raw['normalized_resp'].std()) if len(ref_raw) > 1 else 0.0
    sc = inst.db.doquery('SELECT idx FROM reftank.scales WHERE parameter_num = %s AND current = 1', [pnum])
    if not sc:
        raise ValueError(f'no current scale for parameter {pnum}')
    serial = inst.tank_serial_for_port(inst.STANDARD_PORT_NUM, when=start) or ''
    row_id = inst.upsert_ng_response(inst_num=inst.inst_num, site=inst.site, run_date=start, channel=channel or '', scale_num=int(sc[0]['idx']),
                                     coef0=float(row['intercept']), coef1=float(row['slope']),
                                     unc_fit=float(row['unc_ref_pred']) if pd.notna(row.get('unc_ref_pred')) else 0.0, sigma_ref=sigma_ref, serial_number=serial)
    return {'saved': True, 'fit': {'id': row_id, 'period': pd.Timestamp(start).strftime('%Y-%m-%d %H:%M:%S'), 'slope': float(row['slope']), 'intercept': float(row['intercept'])}}


def _update_week_mf(inst, pnum, channel, week):
    """Recompute and write a week's air-port mole fractions with the method and fit stored for it (ie3_batch for the week)."""
    end = (pd.Timestamp(week) + pd.Timedelta(days=7)).strftime('%Y-%m-%d')
    df = inst.load_data(pnum=pnum, channel=channel, start_date=week, end_date=end)
    if df is None or df.empty:
        return {'saved': False, 'note': 'no data in that week'}
    df = df.loc[df['port'].isin(inst.AIR_PORTS)].copy()
    if df.empty:
        return {'saved': False, 'note': 'no air-port rows in that week'}
    df = inst.calc_mole_fraction(df)
    df.loc[df['height'] == 0, 'mole_fraction'] = 0.0
    inst.upsert_mole_fractions(df)
    return {'saved': True, 'updated': int(df['mole_fraction'].notna().sum()), 'of': int(len(df))}


def op_calweeksave(req):
    """Update Method: record the chosen method for the week and, for a fit method, recompute the week's fit and write it to
    hats.ng_response.  The air-port mole fractions follow with calweekmf."""
    _may_write(req)
    inst = _week_inst(req)
    pnum, channel, week = int(req['pnum']), req.get('channel') or None, _week_start(req['run'])
    method = int(req['method'])
    if method not in inst.MF_METHOD_LABELS:
        raise ValueError('unknown calibration method')
    _audit(req, f'cal week {week} method={inst.MF_METHOD_LABELS[method]}')
    return _store_week_fit(inst, pnum, channel, week, method, req.get('detrend'))


def op_calweekmf(req):
    """Update MF: recompute and write the week's air-port mole fractions with the method and fit saved."""
    _may_write(req)
    inst = _week_inst(req)
    pnum, channel, week = int(req['pnum']), req.get('channel') or None, _week_start(req['run'])
    _audit(req, f'cal week {week} mole fractions')
    return _update_week_mf(inst, pnum, channel, week)


def _floats(a, digits=2):
    """A numeric array as a JSON list, NaN as null."""
    return [None if not np.isfinite(v) else round(float(v), digits) for v in np.asarray(a, dtype=float)]


def _stats(v):
    v = np.asarray(v, dtype=float)
    if not len(v):
        return None
    q1, q3 = np.percentile(v, [25, 75])
    return {'n': int(len(v)), 'mean': round(float(v.mean()), 2), 'sd': round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 2),
            'q1': round(float(q1), 2), 'q3': round(float(q3), 2)}


def op_thermo(req):
    """The M4 GSPC trap thermocouples of a run against its bd log, as logos_data's Figures tab draws
    them (m4_thermocouples): the whole run, then every injection aligned on sample valve open."""
    inst = instrument_for(req['inst'])
    if inst.inst_id != 'm4':
        return {'error': 'The thermocouple figure is for M4 only.'}
    gc_dir = str(inst.gc_dir)
    if not os.path.isdir(gc_dir) and os.path.isdir('/nfs' + gc_dir):      # omi mounts /hats under /nfs
        gc_dir = '/nfs' + gc_dir
    directory = os.path.join(gc_dir, 'MassHunter/GCMS/M4 GSPC Files')
    try:
        bd = m4_thermocouples.bd_file_for_run(directory, _date(req['run']), os.path.join(gc_dir, 'chemstation'))
        d = m4_thermocouples.thermocouple_data(bd, directory)
    except (FileNotFoundError, SystemExit) as e:
        return {'error': str(e)}
    t = d['t']
    span = lambda pairs: [[a.strftime('%Y-%m-%d %H:%M:%S'), b.strftime('%Y-%m-%d %H:%M:%S')] for a, b in pairs]
    return {
        'bd': bd.name, 'dir': str(bd.parent), 'n': d['n'],
        't': t.datetime.dt.strftime('%Y-%m-%d %H:%M:%S').tolist(),
        'therm0': _floats(t.therm0), 'therm1': _floats(t.therm1),
        'cryo': span(d['cryo']), 'gc_cryo': span(d['gc_cryo']),
        'grid': _floats(d['grid_min'], 4),
        'inj0': [_floats(y, 1) for y in d['inj'][0]], 'inj1': [_floats(y, 1) for y in d['inj'][1]],
        'mean0': _floats(d['inj'][0].mean(0)), 'mean1': _floats(d['inj'][1].mean(0)),
        'markers': [[name, round(float(x), 4)] for name, x in d['markers']],
        'cold_end': round(float(d['cold_end']), 4),
        'cold': _stats(d['cold']), 'hot': _stats(d['hot']),
    }


TREND_INSTS = ('m4',)       # instruments whose ADDITIONAL_DATA_COLUMNS are hats.ng_ancillary_data columns
TREND_TYPES = {8: 'std', 1: 'flask', 5: 'pfp', 7: 'tank', 6: 'zero', 10: 'test'}     # run_type_num -> the page's sample type
# Analytes whose response the Trends figure also offers (listed after `TREND_RESP_AFTER`), as load_data computes it:
# 'resp:<pnum>' the normalized response (response per pressure over the standards' smoothed curve), 'area:<pnum>' the
# response per pressure (area / net_pressure), not normalized.  Scott Clingan's diagnostics: HFC-134a for the MSD's
# response, n-pentane for the Mg(ClO4)2 dryer (2026-12-15).
TREND_RESP = {'m4': {20: 'HFC-134a', 56: 'nPent'}}
# 'resp' (normalized) was offered first; Geoff dropped it 2026-12-15 (area/net_pressure is the more useful one).
# To offer it again, add 'resp': ('norm. resp.', 'normalized_resp') below.
TREND_RESP_KINDS = {'area': ('area/p', 'area')}     # area/p = area / net_pressure
TREND_RESP_AFTER = 'repeller'


def trend_values(inst):
    """The Trends figure's values, [value, label] in menu order: the Additional columns, then each TREND_RESP
    analyte's normalized response after TREND_RESP_AFTER (or at the end)."""
    cols = [[c, c] for c in getattr(inst, 'ADDITIONAL_DATA_COLUMNS', ())]
    resp = [[f'{k}:{p}', f'{name} {label}'] for p, name in TREND_RESP.get(inst.inst_id, {}).items()
            for k, (label, _) in TREND_RESP_KINDS.items()]
    at = next((k + 1 for k, (c, _) in enumerate(cols) if c == TREND_RESP_AFTER), len(cols))
    return cols[:at] + resp + cols[at:]


def _trend_events(inst, start, end):
    """The confirmed instrument events in a date range (hats.ng_inst_logs rows with an event_label, reviewed on omi
    hats/m4_events.php), for the Trends figure's lines."""
    rows = inst.doquery(
        'SELECT l.note_datetime t, l.event_label label, l.note detail, c.category cat FROM hats.ng_inst_logs l '
        'LEFT JOIN hats.ng_inst_log_category_map m ON m.log_idx = l.idx AND m.is_primary = 1 '
        'LEFT JOIN hats.ng_inst_logs_categories c ON c.idx = m.category_idx '
        "WHERE l.inst_num = %s AND l.event_label IS NOT NULL AND l.event_status = 'confirmed' "
        'AND l.note_datetime BETWEEN %s AND %s ORDER BY l.note_datetime, l.idx', [int(inst.inst_num), start, end]) or []
    return [{'t': pd.Timestamp(r['t']).strftime('%Y-%m-%d %H:%M:%S'), 'label': r['label'], 'detail': r['detail'] or '',
             'cat': r['cat'] or 'other'} for r in rows]


def op_trend(req):
    """One Additional value (hats.ng_ancillary_data) for every injection in a date range, by analysis time, with each
    one's sample type, and the confirmed instrument events: the Trends figure.  Reads the tables, not ng_data_processing_view, which has a row per analyte."""
    inst = instrument_for(req['inst'])
    if inst.inst_id not in TREND_INSTS:
        return {'error': 'The Trends figure is for M4 only.'}
    col = str(req['col'])
    names = dict(trend_values(inst))
    if col not in names:       # also what makes it safe in the SQL
        raise ValueError(f'unknown column {col!r}')
    start, end = _date(req['start']), _date(req['end'])
    if col.split(':')[0] in TREND_RESP_KINDS:
        return _trend_resp(inst, col, names[col], start, end)
    # The pfp_ columns are filled only for PFPs: -1 (pressures: 0 for other samples) where there is no value.
    pfp = f'AND a.run_type_num = 5 AND x.{col} >= 0' if col.startswith('pfp') else ''
    rows = inst.doquery(
        f'SELECT a.analysis_time t, a.run_time run, a.run_type_num rt, a.port_info label, x.{col} v '
        'FROM hats.ng_analysis a JOIN hats.ng_ancillary_data x ON x.analysis_num = a.num '
        f'WHERE a.inst_num = %s AND a.analysis_time BETWEEN %s AND %s AND x.{col} IS NOT NULL {pfp} '
        'ORDER BY a.analysis_time', [int(inst.inst_num), start, end]) or []
    return _trend_reply(inst, col, col, pd.DataFrame(rows, columns=['t', 'run', 'rt', 'label', 'v']), start, end)


def _trend_resp(inst, col, name, start, end):
    """op trend for 'resp:<pnum>' / 'area:<pnum>': the analyte's normalized response or area / net_pressure, from
    load_data (runs by run_time, as the Data view; ~2 s for two years of M4)."""
    kind, pnum = col.split(':')
    df = inst.load_data(int(pnum), start_date=start, end_date=end, verbose=False)
    if df.empty:
        df = pd.DataFrame(columns=['t', 'run', 'rt', 'label', 'v'])
    else:
        df = pd.DataFrame({'t': df['analysis_datetime'], 'run': df['run_time'], 'rt': df['run_type_num'],
                           'label': df['port_info'], 'v': df[TREND_RESP_KINDS[kind][1]]})
        df = df[pd.to_numeric(df['v'], errors='coerce').notna()].sort_values('t')
    return _trend_reply(inst, col, name, df, start, end)


def _trend_reply(inst, col, name, df, start, end):
    df['type'] = pd.to_numeric(df['rt']).map(TREND_TYPES)
    df = df[df['type'].notna()]
    runs = _column(df['run'], 'time')
    names = list(dict.fromkeys(runs))                 # each run once; 'run' is the index into 'runs'
    at = {r: k for k, r in enumerate(names)}
    return {'col': col, 'name': name, 't': _column(df['t'], 'time'), 'v': _column(df['v'], 'num'), 'type': df['type'].tolist(),
            'label': _column(df['label'], 'str'), 'run': [at[r] for r in runs], 'runs': names,
            'events': _trend_events(inst, start, end)}


# ---------------------------------------------------------------- Load page: jobs (hats.ng_ingest_jobs)
# The LOGOS Load page queues ingest jobs here; logos_jobs.py on catsdata runs them (its INSTS says which
# instruments and what each action runs).
JOB_TABLE = logos_jobs.TABLE
JOB_COLUMNS = ('num', 'inst', 'action', 'start_time', 'end_time', 'update_gcwerks', 'status', 'requested_by',
               'requested_at', 'started_at', 'finished_at', 'worker', 'command')
JOB_LOG_TAIL = 6000        # characters of log in a list reply; one job's full log comes with 'num'
# Analytes recalculated together whatever is asked (the batch does them as one): checking one on the page checks all.
JOB_LINKED_ANALYTES = {'m4': [['32', '178']]}       # CFC-113 and CFC-113a, deconvolved as a pair
_job_analytes = {}            # Load page instrument id -> its analyte checkboxes (hats.analyte_list rarely changes)
_job_has_analytes = None      # whether hats.ng_ingest_jobs has the analytes column yet (sql/ng_ingest_jobs_analytes.sql)


def _jobs_db():
    return instrument_for('m4').db


def _jobs_analytes_column(db):
    """Whether the jobs table has `analytes` (added 2026-12); until it does, jobs are for every analyte."""
    global _job_has_analytes
    if not _job_has_analytes:
        try:
            _job_has_analytes = bool(db.doquery(f"SHOW COLUMNS FROM {JOB_TABLE} LIKE 'analytes'"))
        except Exception:
            _job_has_analytes = False
    return _job_has_analytes


def _job_columns(db):
    return JOB_COLUMNS + (('analytes',) if _jobs_analytes_column(db) else ())


def job_analytes(inst):
    """A Load page instrument's analyte checkboxes, by display name: [{'v': '22:b', 'label': 'CFC12 (b)'}], the channel
    shown and sent where analyte_list has one (FE3, IE3).  v is what the job's analytes list and the batch's -p take."""
    if inst not in _job_analytes:
        rows = _jobs_db().doquery('SELECT param_num, channel, display_name FROM hats.analyte_list WHERE inst_num = %s',
                                  [logos_jobs.INSTS[inst]['inst_num']]) or []
        out, seen = [], set()
        for r in rows:
            ch = str(r.get('channel') or '').strip().lower()
            ch = '' if ch in ('', '0') else ch
            v = f"{int(r['param_num'])}:{ch}" if ch else str(int(r['param_num']))
            if v in seen:
                continue
            seen.add(v)
            name = str(r.get('display_name') or r['param_num'])
            out.append({'v': v, 'label': f'{name} ({ch})' if ch else name, 'pnum': int(r['param_num'])})
        out.sort(key=lambda a: (a['label'].lower(), a['v']))
        _job_analytes[inst] = out
    return _job_analytes[inst]


_job_action_enum = None


def _jobs_actions(db, cfg):
    """An instrument's Load actions that the table's action column can store: 'recalib' (PRS Recalibrate) needs
    sql/ng_ingest_jobs_recalib.sql, 'finalize' / 'unfinalize' (PRS) sql/ng_ingest_jobs_finalize.sql.  The column is
    read once a service run."""
    global _job_action_enum
    if _job_action_enum is None:
        rows = db.doquery("SELECT column_type FROM information_schema.columns WHERE table_schema = 'hats' "
                          "AND table_name = 'ng_ingest_jobs' AND column_name = 'action'") or []
        ct = str(rows[0]['column_type']) if rows else ''
        _job_action_enum = set(re.findall(r"'([^']*)'", ct)) if ct.lower().startswith('enum') else None
    acts = list(cfg.get('actions', ('fetch', 'reload', 'recalc')))
    return [a for a in acts if _job_action_enum is None or a in _job_action_enum]


def _job_analyte_actions(cfg):
    """The actions of a Load instrument whose steps take an analyte list (the recalculating step)."""
    acts = []
    for a in cfg.get('actions', ('fetch', 'reload', 'recalc')):
        steps = cfg.get(a, ['batch']) if a in logos_jobs.STEP_ACTIONS else cfg['reload'] if a == 'reload' else []
        if set(steps) & logos_jobs.ANALYTE_STEPS:
            acts.append(a)
    return acts


def _job_analyte_list(inst, picked):
    """The page's checked analytes -> the job's analytes text, or None for every analyte (all checked, or none sent).
    Linked analytes (M4's CFC-113 pair) come along together."""
    if picked in (None, '', []):
        return None
    if isinstance(picked, str):
        picked = picked.split(',')
    known = [a['v'] for a in job_analytes(inst)]
    want = {str(v).strip().lower() for v in picked if str(v).strip()}
    bad = sorted(want - set(known))
    if bad:
        raise ValueError(f"not {inst} analytes: {', '.join(bad)}")
    for group in JOB_LINKED_ANALYTES.get(inst, []):
        if want & set(group):
            want |= set(group) & set(known)
    if not want:
        raise ValueError('check at least one analyte')
    if want == set(known):
        return None
    return ','.join(v for v in known if v in want)


def _job_json(r, full_log=False):
    out = {}
    for k in JOB_COLUMNS + ('analytes',):
        v = r.get(k)
        out[k] = pd.Timestamp(v).strftime('%Y-%m-%d %H:%M:%S') if hasattr(v, 'year') else v
    log = r.get('log') or ''
    out['log'] = log if full_log or len(log) <= JOB_LOG_TAIL else '...\n' + log[-JOB_LOG_TAIL:]
    if r.get('started_at') is not None:
        stop = pd.Timestamp(r['finished_at']) if r.get('finished_at') is not None else pd.Timestamp.utcnow().tz_localize(None)
        out['seconds'] = int((stop - pd.Timestamp(r['started_at'])).total_seconds())
    return out


def op_jobs(req):
    """Recent Load jobs, newest first (an instrument's, with 'inst'), or one job with its whole log ('num')."""
    db = _jobs_db()
    cols = ', '.join(_job_columns(db)) + ', log'
    try:
        if req.get('num') is not None:
            rows = db.doquery(f'SELECT {cols} FROM {JOB_TABLE} WHERE num = %s', [int(req['num'])]) or []
            return {'job': _job_json(rows[0], full_log=True) if rows else None}
        where, params = '', []
        if req.get('inst'):
            where, params = 'WHERE inst = %s', [req['inst']]
        n = max(1, min(int(req.get('limit') or 25), 200))
        rows = db.doquery(f'SELECT {cols} FROM {JOB_TABLE} {where} ORDER BY num DESC LIMIT {n}', params) or []
    except Exception as e:
        if "doesn't exist" in str(e):
            return {'jobs': [], 'missing_table': True}
        raise
    now = logos_dates.now_utc()
    analytes = {}
    for k in ([req['inst']] if req.get('inst') in logos_jobs.INSTS else []) + list(req.get('analytes_for') or []):
        if k in logos_jobs.INSTS and k not in analytes:
            analytes[k] = job_analytes(k)
    return {'jobs': [_job_json(r) for r in rows], 'now': logos_dates.sql(now), 'analytes': analytes,
            'insts': {k: {'inst_num': v['inst_num'], 'reload_steps': v['reload'], 'fetch': v.get('fetch'),
                          'actions': _jobs_actions(db, v), 'open_end': bool(v.get('open_end')),
                          # the analyte checkboxes, for the actions that take them (none until the column exists)
                          'analyte_actions': _job_analyte_actions(v) if _jobs_analytes_column(db) else [],
                          'linked': JOB_LINKED_ANALYTES.get(k, [])}
                      for k, v in logos_jobs.INSTS.items()},
            'default_start': logos_dates.sql(logos_dates.default_start(now))}


def op_jobqueue(req):
    """Queue a Load job: action fetch (the daily ingest now), reload (load + recalculate a range, optionally
    re-integrating in GCwerks first), recalc (mole fractions only), recalib (PRS: mole fractions from the stored
    relative ratios and the current tank assignments) or finalize / unfinalize (PRS: the preliminary tag 318 off the
    range's samples, or back on).  start/end are logos_dates DATEs (UTC,
    end inclusive; no end = now)."""
    _may_write(req, 'job')
    inst = req.get('inst')
    action = req.get('action')
    if action == 'means':
        return _queue_means(req)
    if inst not in logos_jobs.INSTS:
        raise ValueError(f"the Load page can't run {inst} yet")
    if action not in logos_jobs.ACTIONS:
        raise ValueError('unknown action')
    if action not in _jobs_actions(_jobs_db(), logos_jobs.INSTS[inst]):
        raise ValueError(f'{JOB_TABLE} cannot store {action} jobs yet (itxbin sql/ng_ingest_jobs_'
                         f"{'finalize' if action in ('finalize', 'unfinalize') else 'recalib'}.sql)"
                         if action in logos_jobs.INSTS[inst].get('actions', ()) else f'{inst} has no {action} jobs')
    start = end = None
    if action != 'fetch':
        start = logos_dates.parse_start(req.get('start') or None)
        if start is None:
            raise ValueError('give a start date')
        end = logos_dates.parse_end(req.get('end')) if req.get('end') else None
        now = logos_dates.now_utc()
        if start > now:
            raise ValueError('the start date is in the future')
        if end is not None and end < start:
            raise ValueError('the end is before the start')
        if end is not None and end >= now:
            end = None
    upd = 1 if action == 'reload' and req.get('update_gcwerks') else 0
    pnum = None
    if inst == 'pr1' and action == 'recalc':
        # PRS recalc (prs_recalc.py) writes the live tables DataQC uses; rw on pr1, as every Load job
        if req.get('pnum') not in (None, '', 0):
            pnum = int(req['pnum'])
            if pnum not in {int(p) for p in instrument_for(inst).analytes.values()}:
                raise ValueError(f'parameter {pnum} is not a PRS analyte')
    db = _jobs_db()
    # Some analytes only (the page's checkboxes): for the actions whose recalculating step takes them
    analytes = None
    if req.get('analytes') not in (None, '', []):
        if action not in _job_analyte_actions(logos_jobs.INSTS[inst]):
            raise ValueError(f'a {inst} {action} job is for every analyte')
        if not _jobs_analytes_column(db):
            raise ValueError(f'{JOB_TABLE} has no analytes column yet (itxbin sql/ng_ingest_jobs_analytes.sql): '
                             'queue the job for every analyte, or ask for the column')
        analytes = _job_analyte_list(inst, req['analytes'])
    job = {'inst': inst, 'action': action, 'start_time': start, 'end_time': end, 'update_gcwerks': upd,
           'parameter_num': pnum, 'analytes': analytes}
    logos_jobs.plan(job)       # the same check the worker makes, so a bad job never reaches the queue
    has_col = _jobs_analytes_column(db)
    busy = db.doquery(f"SELECT num FROM {JOB_TABLE} WHERE inst = %s AND status = 'queued' AND action = %s "
                      'AND start_time <=> %s AND end_time <=> %s AND update_gcwerks = %s AND parameter_num <=> %s'
                      + (' AND analytes <=> %s' if has_col else ''),
                      [inst, action, logos_dates.sql(start), logos_dates.sql(end), upd, pnum]
                      + ([analytes] if has_col else [])) or []
    if busy:
        return {'queued': int(busy[0]['num']), 'duplicate': True}
    db.doquery(f'INSERT INTO {JOB_TABLE} (inst, inst_num, action, start_time, end_time, update_gcwerks, parameter_num, '
               + ('analytes, ' if has_col else '') + 'requested_by, requested_at) VALUES (%s, %s, %s, %s, %s, %s, %s, '
               + ('%s, ' if has_col else '') + '%s, UTC_TIMESTAMP())',
               [inst, logos_jobs.INSTS[inst]['inst_num'], action, logos_dates.sql(start), logos_dates.sql(end), upd, pnum]
               + ([analytes] if has_col else []) + [str(req.get('user') or '')[:64]])
    user = str(req.get('user') or '')[:64]
    rows = db.doquery(f'SELECT num, inst, action FROM {JOB_TABLE} WHERE requested_by = %s ORDER BY num DESC LIMIT 1', [user]) or []
    # As _queue_means: an ENUM inst column without this instrument (pr1 was added after m4, fe3, ie3-smo) stores '' with no
    # error on a non-strict server, and the worker would never run the job.
    if not rows or rows[0]['inst'] != inst or rows[0]['action'] != action:
        got = f"inst={rows[0]['inst']!r} action={rows[0]['action']!r}" if rows else 'no row'
        raise ValueError(f"{JOB_TABLE} did not store the job as asked ({got}): add {inst!r} to its inst column if it is an ENUM")
    _audit(req, f"job {rows[0]['num']} {action} {logos_dates.sql(start)}..{logos_dates.sql(end)} update={upd}"
                + (f' pnum={pnum}' if pnum else '') + (f' analytes={analytes}' if analytes else ''))
    return {'queued': int(rows[0]['num'])}


def _queue_means(req):
    """Queue a 'means' job (the Data page's Update monthly means): hats.ng_insitu_monthly_means of one analyte ('pnum') or,
    without one, of every analyte, rebuilt by insitu_monthly_means_batch.py in logos_jobs.py.  A queued job that already
    covers it (the same analyte, or every analyte) is returned in place of a new one."""
    inst = req.get('inst')
    if inst not in logos_jobs.MEANS_INSTS:
        raise ValueError(f'monthly means are kept for the in situ instruments only, not {inst}')
    pnum = int(req['pnum']) if req.get('pnum') not in (None, '', 0) else None
    if pnum is not None and pnum not in {int(p) for p in instrument_for(inst).analytes.values()}:
        raise ValueError(f'parameter {pnum} is not one of {inst}\'s analytes')
    job = {'inst': inst, 'action': 'means', 'parameter_num': pnum}
    logos_jobs.plan(job)
    db = _jobs_db()
    busy = db.doquery(f"SELECT num FROM {JOB_TABLE} WHERE inst = %s AND status = 'queued' AND action = 'means' "
                      'AND (parameter_num IS NULL OR parameter_num <=> %s) ORDER BY num LIMIT 1', [inst, pnum]) or []
    if busy:
        return {'queued': int(busy[0]['num']), 'duplicate': True}
    user = str(req.get('user') or '')[:64]
    db.doquery(f'INSERT INTO {JOB_TABLE} (inst, inst_num, action, parameter_num, update_gcwerks, requested_by, requested_at) '
               "VALUES (%s, %s, 'means', %s, 0, %s, UTC_TIMESTAMP())",
               [inst, logos_jobs.MEANS_INSTS[inst]['inst_num'], pnum, user])
    # Read the row back as stored: a column that cannot hold a value (an ENUM without 'means' or this inst id, with the
    # server not in strict mode) keeps '' instead, with no error, and the worker would only fail the job later.
    rows = db.doquery(f'SELECT num, inst, action FROM {JOB_TABLE} WHERE requested_by = %s ORDER BY num DESC LIMIT 1', [user]) or []
    if not rows or rows[0]['action'] != 'means' or rows[0]['inst'] != inst:
        got = f"inst={rows[0]['inst']!r} action={rows[0]['action']!r}" if rows else 'no row'
        raise ValueError(f"{JOB_TABLE} did not store the job as asked ({got}): add 'means' to its action column "
                         f"(and {inst!r} to inst) if they are ENUMs")
    _audit(req, f"job {rows[0]['num']} means pnum={pnum if pnum is not None else 'all'}")
    return {'queued': int(rows[0]['num'])}


def op_jobcancel(req):
    """Cancel a job that hasn't started."""
    _may_write(req, 'job')
    db = _jobs_db()
    num = int(req['num'])
    rows = db.doquery(f'SELECT inst, status FROM {JOB_TABLE} WHERE num = %s', [num]) or []
    if not rows:
        raise ValueError(f'no job {num}')
    if rows[0]['inst'] != req.get('inst'):
        raise ValueError(f"job {num} is for {rows[0]['inst']}, not {req.get('inst')}")
    if rows[0]['status'] != 'queued':
        return {'cancelled': False, 'status': rows[0]['status']}
    db.doquery(f"UPDATE {JOB_TABLE} SET status = 'cancelled', finished_at = UTC_TIMESTAMP(), "
               "log = CONCAT(COALESCE(log, ''), %s) WHERE num = %s AND status = 'queued'",
               [f"cancelled by {req.get('user')}\n", num])
    _audit(req, f'job {num} cancelled')
    return {'cancelled': True}


# ── Timeseries view ──

def _ts_analyte_ranges(inst, names):
    """analyte_ranges() for the Timeseries view's names ({name: pnum}), matched by parameter_num."""
    ranges = analyte_ranges(inst)
    byp = {int(inst.analytes[n]): r for n, r in ranges.items()}
    return {n: byp[int(p)] for n, p in names.items() if int(p) in byp}


def op_tsinit(req):
    """The Timeseries view's controls for an instrument: its analytes, sites by latitude with the desktop's colours,
    the default sites, the exports it has, and the tag names and layout for Multi-Tag."""
    inst = instrument_for(req['inst'])
    ts = tsweb.HeadlessTimeseries(inst)
    cfg = configparser.ConfigParser()
    cfg.read(os.path.join(_HERE, 'logosdata', 'logos_data.conf'))
    site = getattr(inst, 'site', None)
    defaults = [site.upper()] if site else ['BRW', 'MLO', 'SMO', 'SPO']
    aircore = inst.inst_num == tsweb.BLD1_INST_NUM
    if aircore:      # BLD1: the site buttons choose fECD surface data; NWR is the nearest background site to the launches
        ts.sites_by_lat, ts.site_lat_map = tsweb.bld1_sites()
        defaults = ['NWR']
    # PRS: PFPs from about 50 sites, each its own <SITE>_PFP pseudo-site, behind the page's PFP button; the flask sites
    # keep the instrument's list (its MLO_PFP / MKO_PFP move to the PFP list)
    pfp_sites = tsweb.prs_pfp_sites(inst) if inst.inst_id == tsweb.PRS_INST_ID else []
    if pfp_sites:
        ts.sites_by_lat = [s for s in ts.sites_by_lat if not s.endswith('_PFP')]
    colours = tsweb.site_colours(ts.sites_by_lat)
    if pfp_sites:
        for pal, cmap in tsweb.site_colours([c for c, _ in pfp_sites]).items():
            colours[pal].update(cmap)
    return {
        'aircore': aircore,
        'insitu': is_insitu(inst),
        'read_only': is_read_only(inst),      # PRS: a point opens its analysis month (months); tags through prs_tags
        'prs_tags': prs_tag_panel(inst) if inst.inst_id == 'prs' else None,     # PRS's own Multi-Tag panel (no S tags here)
        'months': by_month(inst),
        'relstd': not is_insitu(inst) and not is_read_only(inst),      # the Relative Stddev figure reads the ng tables
        'analytes': _ts_shown(inst, cfg, ts.analytes),
        'pnums': {name: int(p) for name, p in ts.analytes.items()},
        'analyte_ranges': _ts_analyte_ranges(inst, ts.analytes),      # PRS: when each was measured (greyed outside the years)
        'linked_pnums': [list(g) for g in LINKED_PNUMS.get(inst.inst_id, [])],
        'default_analyte': cfg.get(f'instrument.{inst.inst_id}', 'default_analyte', fallback=None),
        'sites': [[s, ts.site_lat_map.get(s)] for s in ts.sites_by_lat],
        'default_sites': [s for s in defaults if s in ts.sites_by_lat],
        'pfp_sites': pfp_sites,
        'colours': colours,
        'exports': tsweb.export_kinds(inst),
        'start': str(inst.start_date)[:4],
        'last_data': last_data_time(req['inst'], inst),
        'tags': tag_dictionary(inst),
        'info_tags': sorted(_INFO_TAG_NUMS),
        'tag_layout': [] if inst.inst_id == 'prs' else [[section, [list(e) for e in entries]] for section, entries in _TAG_LAYOUT],
        'removable_auto_tags': sorted(_USER_REMOVABLE_AUTO_TAGS),
        'dry_run': bool(DRY_RUN),
    }


def op_ts(req):
    """Every dataset of the desktop's Timeseries figure, for one analyte and year range (all sites)."""
    inst = instrument_for(req['inst'])
    start, end = int(req['start']), int(req['end'])
    if not 1970 <= start <= end <= 2100:
        raise ValueError('bad year range')
    return tsweb.timeseries(inst, str(req['analyte']), start, end, with_means=bool(req.get('means', True)))


def op_tsmeans(req):
    """The flask (and OTTO) 10-day and monthly means, off by default: read when one is ticked."""
    inst = instrument_for(req['inst'])
    start, end = int(req['start']), int(req['end'])
    if not 1970 <= start <= end <= 2100:
        raise ValueError('bad year range')
    return {'sets': tsweb.means(inst, str(req['analyte']), start, end)}


# The M-system's older instruments, whose mole fractions the M4 time series shows (and tags) as M1/M3 pair means.
_TS_EXTRA_INSTS = {192: (46, 54)}


def _ts_mf_nums(inst, wanted):
    """The requested mole fraction numbers, all of which must be this instrument's (M4: the M-system's)."""
    nums = sorted({int(n) for n in wanted or []})
    if not nums or len(nums) > 20000:
        raise ValueError('no points selected' if not nums else 'too many points at once')
    if is_insitu(inst):
        sql = ('SELECT mf.num FROM hats.ng_insitu_mole_fractions mf JOIN hats.ng_insitu_analysis a ON a.num = mf.analysis_num '
               f'WHERE a.inst_num = %s AND a.site_num = %s AND mf.num IN ({",".join(map(str, nums))})')
        params = [int(inst.inst_num), int(inst.site_num)]
    else:
        insts = (int(inst.inst_num),) + _TS_EXTRA_INSTS.get(int(inst.inst_num), ())
        sql = ('SELECT mf.num FROM hats.ng_mole_fractions mf JOIN hats.ng_analysis a ON a.num = mf.analysis_num '
               f'WHERE a.inst_num IN ({",".join(map(str, insts))}) AND mf.num IN ({",".join(map(str, nums))})')
        params = []
    found = {int(r['num']) for r in inst.doquery(sql, params) or []}
    if found != set(nums):
        raise ValueError('some of those points are not this instrument\'s; reload and try again')
    return nums


def _ts_named(inst):
    """The Timeseries view's analytes, {name: pnum}: in situ shows one (preferred channel) stream per compound, named
    without its channel (HeadlessTimeseries); the others use the instrument's names."""
    if not is_insitu(inst):
        return dict(inst.analytes)
    out = {}
    for name, p in inst.analytes.items():
        out.setdefault(re.sub(r'\s+\([^()]+\)\s*$', '', name), p)
    return out


def _ts_shown(inst, cfg, names):
    """The Timeseries view's list: names cut to logos_data.conf's `analytes` as the Data page's is (shown_analytes).  In
    situ a compound stays while any of its channels is listed."""
    shown = {a['name'] for a in shown_analytes(inst, cfg)}
    if is_insitu(inst):
        shown = {re.sub(r'\s+\([^()]+\)\s*$', '', n) for n in shown}
    return [n for n in names if n in shown]


def _ts_targets(inst, req):
    """The analytes a Timeseries tag goes to (the page's analyte boxes, with the one shown), or None for the one shown
    only (no list sent, as before)."""
    if req.get('analytes') is None:
        return None
    return tag_targets(inst, req['analytes'], req.get('analyte'), _ts_named(inst) if is_insitu(inst) else None)


def _ts_spread(inst, nums, targets, current):
    """The mole fraction numbers picked (of the analyte shown) and those of the same analyses for the other analytes
    checked.  In situ, a compound checked stands for every channel it has."""
    others = [a for a in targets or [] if a['name'] != current]
    if not others:
        return nums
    mf = 'hats.ng_insitu_mole_fractions' if is_insitu(inst) else 'hats.ng_mole_fractions'
    anums = set()
    for i in range(0, len(nums), 5000):
        anums |= {int(r['a']) for r in inst.doquery(f'SELECT DISTINCT analysis_num a FROM {mf} '
                                                     f"WHERE num IN ({','.join(map(str, nums[i:i + 5000]))})") or []}
    if not anums:
        return nums
    only, params = inst._analyte_filter(_pairs_of(others), 'mf')
    anums, out = sorted(anums), set(nums)
    for i in range(0, len(anums), 5000):
        out |= {int(r['num']) for r in inst.doquery(f'SELECT mf.num FROM {mf} mf '
                                                     f"WHERE mf.analysis_num IN ({','.join(map(str, anums[i:i + 5000]))}){only}",
                                                     params) or []}
    return sorted(out)


def _prs_comment_measured(db, nums, pnums, comment):
    """prs_tags.comment_points on each analysis for only those of pnums it measured (so no comment-only tag lands on a
    compound the analysis has no data for)."""
    import prs_tags
    if len(pnums) == 1:
        return prs_tags.comment_points(db, nums, pnums, comment)
    groups = {}
    for a, have in prs_tags.measured_by(db, nums).items():
        ps = frozenset(have & set(pnums))
        if ps:
            groups.setdefault(ps, []).append(a)
    for ps, ans in groups.items():
        prs_tags.comment_points(db, ans, sorted(ps), comment)


def _ts_prs(inst, req, check=True):
    """PRS: (analysis_nums, pnum) of a Timeseries tag request.  Its points' mf is the analysis_num (tags are keyed on
    analysis and compound, and the page shows one compound); check: all of them PR1/PR2 analyses."""
    pnum = (inst.analytes or {}).get(str(req.get('analyte')))
    if pnum is None:
        raise ValueError(f"unknown analyte {req.get('analyte')!r}")
    nums = sorted({int(n) for n in req.get('mf_nums') or []})
    if len(nums) > 20000:
        raise ValueError('too many points at once')
    if check:
        if not nums:
            raise ValueError('no points selected')
        found = {int(r['num']) for r in inst.doquery(f'SELECT num FROM hats.analysis WHERE inst_num IN ({prs_inst_sql(inst)}) '
                                                     f'AND num IN ({",".join(map(str, nums))})') or []}
        if found != set(nums):
            raise ValueError("some of those points are not PRS analyses; reload and try again")
    return nums, int(pnum)


def _ts_prs_tags(inst, nums, pnum):
    """{analysis_num: [[tag, comment], ...]}: the compound's hats.flags_internal tags."""
    out = {}
    for i in range(0, len(nums), 5000):
        for r in inst.doquery('SELECT analysis_num n, tag_num t, comment c FROM hats.flags_internal WHERE parameter_num = %s '
                              f"AND tag_num IS NOT NULL AND analysis_num IN ({','.join(map(str, nums[i:i + 5000]))}) "
                              'ORDER BY tag_num', [pnum]) or []:
            out.setdefault(str(int(r['n'])), []).append([int(r['t']), r['c'] or ''])
    return out


def _ts_prs_rejected(inst, nums, pnum):
    """{analysis_num: 0/1}: prs_data_view's rejected_other_than_preliminary, the flag the time series draws."""
    rows = inst.doquery('SELECT analysis_num n, MAX(rejected_other_than_preliminary) r FROM hats.prs_data_view '
                        f"WHERE parameter_num = %s AND analysis_num IN ({','.join(map(str, nums))}) GROUP BY analysis_num",
                        [pnum]) or []
    return {str(int(r['n'])): int(r['r'] or 0) for r in rows}


def prs_ts_tag(req):
    """PRS: a tag on or off samples picked on the time series (prs_tags, DataQC's rules); S tags only from the Data view."""
    import prs_tags
    _may_write(req, 'tags')
    inst = instrument_for(req['inst'])
    nums, pnum = _ts_prs(inst, req)
    tag = int(req['tag'])
    if tag in prs_tags.interpolation_tags(inst.db):
        raise ValueError('S tags (smoothing) are set on standards in the Data view')
    targets = _ts_targets(inst, req)
    pnums = sorted({pnum} | {a['pnum'] for a in targets or []})
    if req['apply']:
        # the compound shown, and the others checked where the analysis measured them
        n = prs_tags.apply_tag(inst.db, nums, [pnum], tag) if len(pnums) == 1 else prs_tags.apply_measured(inst.db, nums, pnums, tag)
    else:
        n = prs_tags.remove_tag(inst.db, nums, pnums, tag)
    # flask and PFP samples only: no tank runs, so no prs_calibrations_update
    _audit(req, f"prs timeseries tag={tag} {'on' if req['apply'] else 'off'} pnums={pnums} rows={n} analyses={nums[:50]}")
    return {'tags': _ts_prs_tags(inst, nums, pnum), 'rej': _ts_prs_rejected(inst, nums, pnum),
            'reject': int(tag_dictionary(inst).get(str(tag), ['', '', 0])[2])}


def _ts_tags(inst, nums):
    tag_table, tag_key, _mf, _idc = _TagHost(inst)._tag_table_info()
    out = {}
    for i in range(0, len(nums), 5000):
        for r in inst.doquery(f'SELECT {tag_key} n, tag_num t, comment c FROM {tag_table} '
                              f"WHERE {tag_key} IN ({','.join(map(str, nums[i:i + 5000]))}) ORDER BY tag_num") or []:
            out.setdefault(str(int(r['n'])), []).append([int(r['t']), r['c'] or ''])
    return out


def op_tstags(req):
    """The tags on some mole fractions (the Multi-Tag selection): {mf_num: [[tag, comment], ...]}."""
    inst = instrument_for(req['inst'])
    if inst.inst_id == 'prs':
        nums, pnum = _ts_prs(inst, req, check=False)
        return {'tags': _ts_prs_tags(inst, nums, pnum) if nums else {}}
    nums = sorted({int(n) for n in req.get('mf_nums') or []})[:20000]
    return {'tags': _ts_tags(inst, nums) if nums else {}}


def op_tstag(req):
    """Put a tag on, or take it off, mole fractions picked on the time series.  Only the tag is written, as on the
    desktop: their mole fractions and the means follow at the next batch run."""
    if instrument_for(req['inst']).inst_id == 'prs':
        return prs_ts_tag(req)
    _may_write(req)
    inst = instrument_for(req['inst'])
    apply = bool(req['apply'])
    tag = _check_tag(req['tag'], apply)
    nums = _ts_mf_nums(inst, req.get('mf_nums'))
    every = _ts_spread(inst, nums, _ts_targets(inst, req), req.get('analyte'))     # with the other analytes checked
    host = _TagHost(inst)
    if apply:
        host._insert_tag_for_mf_nums(every, tag)
    else:
        host._delete_tag_for_mf_nums(every, tag)
    _audit(req, f"timeseries tag={tag} {'on' if apply else 'off'} n={len(nums)} (+{len(every) - len(nums)} other analytes) "
                f"mf_nums={nums[:50]}")
    return {'tags': _ts_tags(inst, nums), 'reject': int(tag_dictionary(inst).get(str(tag), ['', '', 0])[2])}


def op_tscomment(req):
    """Set the comment on every tag of the selected mole fractions (empty clears it).  PRS: an untagged point gets tag 281
    to hold it, and an empty comment removes the comment-only tags (prs_tags.comment_points)."""
    inst = instrument_for(req['inst'])
    if inst.inst_id == 'prs':
        import prs_tags
        _may_write(req, 'tags')
        nums, pnum = _ts_prs(inst, req)
        comment = str(req.get('comment') or '').strip()
        pnums = sorted({pnum} | {a['pnum'] for a in _ts_targets(inst, req) or []})
        _prs_comment_measured(inst.db, nums, pnums, comment)
        _audit(req, f'prs timeseries comment={comment!r} pnums={pnums} n={len(nums)}')
        return {'tags': _ts_prs_tags(inst, nums, pnum)}
    _may_write(req)
    nums = _ts_mf_nums(inst, req.get('mf_nums'))
    comment = str(req.get('comment') or '').strip()[:255] or None
    _TagHost(inst)._save_comment_for_mf_nums(_ts_spread(inst, nums, _ts_targets(inst, req), req.get('analyte')), comment)
    _audit(req, f'timeseries comment={comment!r} n={len(nums)}')
    return {'tags': _ts_tags(inst, nums)}


def op_tsrelstd(req):
    """The Relative Stddev figure: flask means of flask runs, with their spread (flask instruments)."""
    inst = instrument_for(req['inst'])
    if is_insitu(inst) or is_read_only(inst):
        raise ValueError('the Relative Stddev figure is for the M4, FE3 and BLD1 flask runs')
    start, end = int(req['start']), int(req['end'])
    if not 1970 <= start <= end <= 2100:
        raise ValueError('bad year range')
    return tsweb.relstd(inst, str(req['analyte']), start, end)


def op_tspreview(req):
    """The Save section's Plot button: what one export would write (its exporter's own query and preview series)."""
    inst = instrument_for(req['inst'])
    return tsweb.preview(inst, req['kind'], str(req['analyte']), int(req['start']), int(req['end']),
                         [str(s) for s in req.get('sites') or []])


def op_tsexport(req):
    """One of the Timeseries tab's Save exports, as a file (base64) the page hands to the browser."""
    inst = instrument_for(req['inst'])
    out = tsweb.export(inst, req['kind'], str(req['analyte']), int(req['start']), int(req['end']),
                       [str(s) for s in req.get('sites') or []], bool(req.get('all_analytes')))
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {req.get('user')} tsexport {req.get('inst')} {req['kind']} "
          f"{req.get('analyte')} all={bool(req.get('all_analytes'))} -> {out['name']} ({out['files']} files)", flush=True)
    return out


OPS = {'ping': op_ping, 'palette': op_palette, 'init': op_init, 'runs': op_runs, 'load': op_load, 'detrend': op_detrend, 'smooth': op_smooth,
       'chrom': op_chrom, 'cal': op_cal, 'calcurves': op_calcurves, 'calsave': op_calsave, 'calweeks': op_calweeks, 'calweek': op_calweek, 'calweeksave': op_calweeksave, 'calweekmf': op_calweekmf, 'tag': op_tag, 'comment': op_comment, 'save': op_save, 'copyall': op_copyall, 'thermo': op_thermo, 'trend': op_trend,
       'runnote': op_runnote, 'runnotesave': op_runnotesave, 'runtype': op_runtype,
       'jobs': op_jobs, 'jobqueue': op_jobqueue, 'jobcancel': op_jobcancel, 'prsrecalc': op_prsrecalc,
       'tsinit': op_tsinit, 'ts': op_ts, 'tstags': op_tstags, 'tstag': op_tstag, 'tscomment': op_tscomment, 'tsexport': op_tsexport,
       'tsrelstd': op_tsrelstd, 'tspreview': op_tspreview, 'tsmeans': op_tsmeans}


READ_OPS = {'ping', 'init', 'runs', 'load', 'smooth', 'chrom', 'cal', 'calcurves', 'calweeks', 'calweek', 'detrend', 'thermo', 'trend', 'runnote', 'jobs',
            'tsinit', 'ts', 'tstags', 'tsexport', 'tsrelstd', 'tspreview', 'tsmeans'}


def _lost_connection(e):
    """True for a MySQL error meaning the connection itself is gone."""
    inner = e.args[0] if e.args and isinstance(e.args[0], BaseException) else e   # the wrapper nests it
    code = inner.args[0] if inner.args and isinstance(inner.args[0], int) else None
    return code in (2006, 2013, 2055)


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        creds = self.request.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('3i'))
        _pid, uid, _gid = struct.unpack('3i', creds)
        if uid not in self.server.allowed_uids:
            self.wfile.write(b'{"error": "not allowed"}\n')
            return
        while True:
            line = self.rfile.readline(MAX_LINE)
            if not line.strip():
                return
            t0 = time.time()
            try:
                req = json.loads(line)
                with _lock:
                    try:
                        out = OPS[req['op']](req)
                    except Exception as e:
                        # A cached instrument's MySQL connection goes stale while the page sits idle
                        # (2006 gone away / 2013 lost connection). Reads reconnect and run once more;
                        # writes do not, as a commit may have gone through before the drop.
                        if not (_lost_connection(e) and req['op'] in READ_OPS):
                            raise
                        print(f"{req['op']}: {e}; reconnecting and retrying", flush=True)
                        _instruments.clear()
                        _batches.clear()
                        out = OPS[req['op']](req)
            except KeyError as e:
                out = {'error': f'missing or unknown {e}'}
            except Exception as e:      # the page shows it; the log has the trace
                traceback.print_exc()
                out = {'error': f'{type(e).__name__}: {e}'}
            out['svc_ms'] = round((time.time() - t0) * 1000, 1)
            self.wfile.write(json.dumps(out, allow_nan=False, separators=(',', ':')).encode() + b'\n')
            self.wfile.flush()


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--socket', default=DEFAULT_SOCKET)
    ap.add_argument('--web-user', default='apache', help='user the web server connects as')
    ap.add_argument('--dry-run', metavar='FILE',
                    help='write statements that would change the database to FILE instead of running them')
    args = ap.parse_args()
    global DRY_RUN
    DRY_RUN = args.dry_run

    allowed = {os.getuid()}
    try:
        allowed.add(pwd.getpwnam(args.web_user).pw_uid)
    except KeyError:
        print(f'no user {args.web_user!r} here; only uid {os.getuid()} may connect', file=sys.stderr)

    # Refuse to replace a socket another running service is answering on.
    if os.path.exists(args.socket):
        probe = socket.socket(socket.AF_UNIX)
        try:
            probe.connect(args.socket)
            sys.exit(f'a service is already listening on {args.socket}')
        except OSError:
            os.unlink(args.socket)
        finally:
            probe.close()

    server = Server(args.socket, Handler)
    os.chmod(args.socket, 0o666)        # the uid check above is the gate
    server.allowed_uids = allowed
    print(f'logos_data_service pid {os.getpid()} on {args.socket}, uids {sorted(allowed)}', flush=True)
    try:
        server.serve_forever()
    finally:
        try:
            os.unlink(args.socket)
        except OSError:
            pass


if __name__ == '__main__':
    main()
