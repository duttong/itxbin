#!/usr/bin/env python3
"""Export Perseus (PRS: PR1 + PR2) results from GCwerks and load them into the hats tables.

    prs_ingest.py                    # the default window: from the start of last month to now
    prs_ingest.py -s 2603            # from March 2026
    prs_ingest.py --steps update,export,load -s 2610

The steps run the Perseus_Scripts tools (github duttong/Perseus_Scripts, deployed next to this script
as Perseus_Scripts/), which write the legacy PRS tables only: hats.analysis, hats.raw_data,
hats.ancillary_data and hats.flags_internal. Nothing new is written. PRS mole fractions
(hats.mole_fractions) come from the legacy processing chain, so there is no batch step.

  update   gcupdate from the range's month + gccalc on the Perseus GCwerks folder (off by default)
  export   pr1_export.py YYMM: gcexport of every analyte to /hats/gc/pr1/results/data_<analyte>.csv
  load     pr1_gcwerks2db.py YYMM: those files into the hats tables (upserts)

Both PRS tools take a start month only and work to the newest data, so a range's end (-e) is not
passed on: the load upserts every row from the start month on, which only rewrites rows with the
values GCwerks has now. The run holds logos_lock 'pr1' (the Load page's id for PRS).
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

import ingest_common
import logos_dates
import logos_lock


STEPS = ("update", "export", "load")
DAILY = ("export", "load")
GC_DIR = "/data/Perseus-1"          # the Perseus GCwerks folder on catsdata (pr1_export.PRS_base.gcwerks_dir)
GCWERKS = "/hats/gc/gcwerks-3/bin"
PRS_START = "2015-06-01"            # PRS_base.pr1_start_date: earlier data is not used
LOCK = "pr1"
PRS_SCRIPTS = Path(__file__).resolve().parent / "Perseus_Scripts"


def prs_script(name):
    path = PRS_SCRIPTS / name
    if not path.is_file():
        sys.exit(f"{path} not found: deploy github duttong/Perseus_Scripts to {PRS_SCRIPTS}")
    return [sys.executable, str(path)]


def commands(steps, yymm, update_yymm):
    """The (step, argv) list for the steps asked, in run order.  yymm: where the export and load start;
    update_yymm: where gcupdate starts (last month, or the range's month when that is earlier)."""
    cmds = []
    if "update" in steps:
        cmds += [("update", [f"{GCWERKS}/gcupdate", "-gcdir", GC_DIR, update_yymm]),
                 ("update", [f"{GCWERKS}/gccalc", "-gcdir", GC_DIR])]
    if "export" in steps:
        cmds.append(("export", prs_script("pr1_export.py") + [yymm]))
    if "load" in steps:
        cmds.append(("load", prs_script("pr1_gcwerks2db.py") + [yymm]))
    return cmds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    logos_dates.add_range_args(parser)
    ingest_common.add_steps_arg(parser, STEPS, DAILY)
    args = parser.parse_args()
    try:
        start, end = logos_dates.resolve(args, inst_start=PRS_START)
        steps = ingest_common.parse_steps(args.steps, STEPS)
    except ValueError as e:
        parser.error(str(e))
    start = start if start is not None else logos_dates.parse_start(PRS_START)
    yymm = logos_dates.yymm(start)
    print(f"PRS ingest: steps {','.join(s for s in STEPS if s in steps)}; from {yymm} "
          f"(range {start} to {end})", flush=True)
    if end < logos_dates.now_utc() - pd.Timedelta(days=1):
        print(f"note: the PRS export and loader work from {yymm} to the newest data; the end {end} is not passed on",
              flush=True)
    cmds = commands(steps, yymm, ingest_common.gcupdate_yymm(GC_DIR, start, False))
    lock = logos_lock.acquire(LOCK)      # held until exit
    for _step, cmd in cmds:
        print("Running: " + " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    lock.close()


if __name__ == "__main__":
    main()
