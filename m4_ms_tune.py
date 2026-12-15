#!/usr/bin/env python3
"""
m4_ms_tune.py [-s DATE] [-e DATE] [--all] [--redo] [-i]

M4's mass spec settings into hats.ng_ancillary_data: emv (electron multiplier volts), filament (1 or 2) and
repeller (volts), one value of each per injection.  They are what the method and tune file set, not measurements.

MassHunter writes them to <data>/[YYYY/]bdMMDDYY/<injection>.D/acqmeth.txt at the end of the injection, with the
time in its header.  An injection lasts about 18 minutes and the next one starts about 22 after it, so a file
belongs to the analysis that started MIN_LAG to MAX_LAG minutes before the header's time.

Only analyses without an emv are looked up (so the daily run, a step of m4_ingest.py, reads the new runs' files
only); --redo reads every file of the range again.  Without -i nothing is written.
Columns: sql/ng_ancillary_data_ms_tune.sql.
"""
import argparse
import bisect
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import logos_dates

sys.path.append('/ccg/src/db/db_utils')
import db_conn  # noqa: E402

INST_NUM = 192
DATA_DIR = Path('/hats/gc/m4/MassHunter/GCMS/1/data')
COLUMNS = ('emv', 'filament', 'repeller')
MIN_LAG, MAX_LAG = timedelta(minutes=14), timedelta(minutes=21)
HEADER_TIME_RE = re.compile(r'\b[A-Z][a-z]{2} ([A-Z][a-z]{2} [ \d]\d \d\d:\d\d:\d\d \d{4})')
VALUE_RE = {
    'emv': re.compile(r'(-?[\d.]+)\s*:\s*Actual EMV'),
    'filament': re.compile(r'(-?[\d.]+)\s*:\s*FILAMENT'),
    'repeller': re.compile(r'(-?[\d.]+)\s*:\s*REPELLER'),
}


def read_acqmeth(path):
    """(end time, {column: value}) of one acqmeth.txt, or None when it is missing, unfinished or has no tune values."""
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    text = raw.decode('utf-16' if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else 'latin-1', errors='ignore')
    when = HEADER_TIME_RE.search(text)
    found = {c: r.search(text) for c, r in VALUE_RE.items()}
    if not when or not all(found.values()):
        return None
    values = {c: float(m[1]) for c, m in found.items()}
    values['filament'] = int(values['filament'])
    return datetime.strptime(when[1], '%b %d %H:%M:%S %Y'), values


def acqmeth_files(day):
    """The acqmeth.txt files of the runs that started on a date: the data folder or its year folder."""
    name = f'bd{day:%m%d%y}*'
    return [f for parent in (DATA_DIR, DATA_DIR / str(day.year)) for f in parent.glob(f'{name}/*.D/acqmeth.txt')]


def match(times, when):
    """The index in times (sorted analysis start times) of the injection that ended at when, or None."""
    k = bisect.bisect_right(times, when - MIN_LAG) - 1
    return k if k >= 0 and when - times[k] <= MAX_LAG else None


def main():
    ap = argparse.ArgumentParser(description="Load M4's EMV, filament and repeller settings from MassHunter's files.")
    logos_dates.add_range_args(ap)
    ap.add_argument('--redo', action='store_true', help='also analyses that already have the values')
    ap.add_argument('-i', '--insert', action='store_true', help='write to hats.ng_ancillary_data (default: report only)')
    args = ap.parse_args()
    try:
        start, end = logos_dates.resolve(args, inst_start='2023-12-01')
    except ValueError as e:
        ap.error(str(e))

    db = db_conn.HATS_ng()
    have = {r['COLUMN_NAME'] for r in db.doquery(
        "SELECT COLUMN_NAME FROM information_schema.COLUMNS WHERE TABLE_SCHEMA = 'hats' "
        "AND TABLE_NAME = 'ng_ancillary_data'") or []}
    ready = set(COLUMNS) <= have
    if not ready:
        print('hats.ng_ancillary_data has no emv, filament, repeller columns yet: run sql/ng_ancillary_data_ms_tune.sql.')
        if args.insert:
            return
    missing = 'AND x.emv IS NULL' if ready and not args.redo else ''
    rows = db.doquery(
        'SELECT a.num, a.analysis_time, a.run_time FROM hats.ng_analysis a '
        'JOIN hats.ng_ancillary_data x ON x.analysis_num = a.num '
        f'WHERE a.inst_num = {INST_NUM} AND a.run_time BETWEEN %s AND %s {missing} '
        'ORDER BY a.analysis_time', [logos_dates.sql(start), logos_dates.sql(end)]) or []
    times = [r['analysis_time'] for r in rows]
    files = [f for day in sorted({r['run_time'].date() for r in rows}) for f in acqmeth_files(day)]
    with ThreadPoolExecutor(8) as pool:
        read = list(pool.map(read_acqmeth, files))

    found, unread, unmatched = {}, 0, 0
    for item in read:
        if item is None:
            unread += 1
            continue
        k = match(times, item[0])
        if k is None:
            unmatched += 1
        else:
            found[rows[k]['num']] = item[1]
    print(f'{len(rows)} M4 analyses to fill, {len(files)} files: {len(found)} matched, {len(rows) - len(found)} analyses '
          f'without a file, {unread} files without values, {unmatched} files of other analyses')
    runs = {}
    for r in rows:
        runs.setdefault(r['run_time'], []).append(r['num'] in found)
    for run, ok in runs.items():
        if not all(ok):
            print(f'  run {run}: {ok.count(False)} of {len(ok)} without values')
    if not args.insert:
        print('Nothing written (add -i).')
        return
    sql = f"UPDATE hats.ng_ancillary_data SET {', '.join(f'{c} = %s' for c in COLUMNS)} WHERE analysis_num = %s"
    params = []
    for num, values in found.items():
        params.append([*(values[c] for c in COLUMNS), num])
        if db.doMultiInsert(sql, params):
            params = []
    if params:
        db.doMultiInsert(sql, params, all=True)
    print(f'Updated {len(found)} rows of hats.ng_ancillary_data.')


if __name__ == '__main__':
    main()
