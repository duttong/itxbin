#!/usr/bin/env python3
"""Export Perseus (PRS: PR1 + PR2) results from GCwerks and load them into the hats tables.

    prs_ingest.py                    # the default window: from the start of last month to now
    prs_ingest.py -s 2603            # from March 2026
    prs_ingest.py --steps update,export,load -s 2610
    prs_ingest.py --steps recalc -s 2611 -e 2611 [-p 29[,30,...]]
    prs_ingest.py --steps recalib -s 2611 -e 2611 [-p 29[,30,...]]
    prs_ingest.py --steps finalize -s 2610 -e 2612 [-p 29[,30,...]]

The steps run the Perseus_Scripts tools (github duttong/Perseus_Scripts, deployed next to this script
as Perseus_Scripts/), which write the legacy PRS tables only: hats.analysis, hats.raw_data,
hats.ancillary_data and hats.flags_internal. Nothing new is written. PRS mole fractions
(hats.mole_fractions) come from the legacy processing chain (DataQC's daily recalc), so the daily set has no
recalc step.

  update   gcupdate from the range's month + gccalc on the Perseus GCwerks folder (off by default)
  export   pr1_export.py YYMM [-e END]: gcexport of every analyte to /hats/gc/pr1/results/data_<analyte>.csv,
           from the start's month (to END with gcexport -maxdate)
  load     pr1_gcwerks2db.py START [-e END]: those files into the hats tables (upserts), the exact range
  recalib  prs_recalc.py --recalibrate -s START [-e END] [-p PNUM] -i (once per -p parameter_num): DataQC's Recalibrate,
           mole fractions = the stored relative ratios x the current tank assignments (after a tank value changes);
           not in the daily set
  recalc   prs_recalc.py -s START [-e END] [-p PNUM] -i (once per -p parameter_num): DataQC's Recalc in Python (Lowess of the standards into
           hats.interp_std_response, then prs_calc_mole_fractions); not in the daily set (PRS still runs on DataQC)
  finalize   prs_finalize.py -s START [-e END] [-p LIST] -i: DataQC's Finalize, the preliminary reject tag 318 off the
             compounds' samples analysed in the range (319 stays); not in the daily set
  unfinalize prs_finalize.py --unfinalize ...: 318 back where 319 is (undoes a finalize)

An end in the past is passed on (-e, inclusive); a range ending now runs to the newest data, as the daily
run does, so the loader still drops a trailing unfinished chromatogram. An end, or a start that is not a
month's first second, needs Perseus_Scripts from 2026-12 (-e, and starts other than YYMM). The run holds logos_lock 'pr1' (the Load page's id for PRS).
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

import ingest_common
import logos_dates
import logos_lock


STEPS = ("update", "export", "load", "recalib", "recalc", "finalize", "unfinalize")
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


def commands(steps, start, end, update_yymm, pnums=None):
    """The (step, argv) list for the steps asked, in run order.  start, end: the range (Timestamps; end None
    = to the newest data); update_yymm: where gcupdate starts (last month, or the range's month when earlier);
    pnums: the parameter_nums the recalib, recalc and (un)finalize steps do: one prs_recalc.py run each, one
    prs_finalize.py run for all (None = all in one run)."""
    until = ["-e", logos_dates.sql(end)] if end is not None else []
    cmds = []
    if "update" in steps:
        cmds += [("update", [f"{GCWERKS}/gcupdate", "-gcdir", GC_DIR, update_yymm]),
                 ("update", [f"{GCWERKS}/gccalc", "-gcdir", GC_DIR])]
    if "export" in steps:
        cmds.append(("export", prs_script("pr1_export.py") + [logos_dates.yymm(start)] + until))
    if "load" in steps:
        # A month's start goes as YYMM, which every pr1_gcwerks2db.py takes (the daily run's start of last month)
        first = logos_dates.yymm(start) if start == start.normalize() and start.day == 1 else logos_dates.sql(start)
        cmds.append(("load", prs_script("pr1_gcwerks2db.py") + [first] + until))
    for step, extra in (("recalib", ["--recalibrate"]), ("recalc", [])):
        if step in steps:
            # this run holds the 'pr1' lock already
            for pnum in (pnums or [None]):
                cmds.append((step, prs_script("prs_recalc.py") + extra + ["-s", logos_dates.sql(start)] + until
                             + (["-p", str(int(pnum))] if pnum else []) + ["-i", "--no-lock"]))
    for step, extra in (("finalize", []), ("unfinalize", ["--unfinalize"])):
        if step in steps:
            # to the range's end even when it runs to now (no unfinished chromatogram to leave out: tags only)
            cmds.append((step, prs_script("prs_finalize.py") + extra + ["-s", logos_dates.sql(start)]
                         + (until or ["-e", logos_dates.sql(logos_dates.now_utc())])
                         + (["-p", ",".join(str(int(p)) for p in pnums)] if pnums else []) + ["-i", "--no-lock"]))
    return cmds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    logos_dates.add_range_args(parser)
    ingest_common.add_steps_arg(parser, STEPS, DAILY)
    parser.add_argument("-p", "--pnum", default="all", metavar="LIST",
                        help="recalib, recalc and (un)finalize steps: parameter_nums, comma separated (default all)")
    args = parser.parse_args()
    try:
        start, end = logos_dates.resolve(args, inst_start=PRS_START)
        steps = ingest_common.parse_steps(args.steps, STEPS)
        wanted = ingest_common.parse_params(args.pnum)
    except ValueError as e:
        parser.error(str(e))
    pnums = None if wanted is None else list(dict.fromkeys(p for p, _ in wanted))
    start = start if start is not None else logos_dates.parse_start(PRS_START)
    # An end at (or within a minute of) now means the newest data: no -e, so a chromatogram still running is left out
    end = end if end < logos_dates.now_utc() - pd.Timedelta(minutes=1) else None
    print(f"PRS ingest: steps {','.join(s for s in STEPS if s in steps)}; "
          f"range {start} to {end if end is not None else 'the newest data'}", flush=True)
    cmds = commands(steps, start, end, ingest_common.gcupdate_yymm(GC_DIR, start, False), pnums)
    lock = logos_lock.acquire(LOCK)      # held until exit
    for _step, cmd in cmds:
        print("Running: " + " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    lock.close()


if __name__ == "__main__":
    main()
