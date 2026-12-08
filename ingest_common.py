"""Shared pieces of m4_ingest.py, fe3_ingest.py and ie3_ingest.py: the --steps option, the YYMM
gcupdate starts from, and the -p analyte list their batch step (and the batch scripts) take.

Each ingest script lists its steps in order and which run by default (the daily cron run). --steps
picks a subset by name, comma separated; they still run in the script's order. The LOGOS Load page's
jobs (logos_jobs.py) use it, e.g. a reload is `--steps load,batch -s .. -e ..`.
"""

import datetime
from pathlib import Path

import logos_dates


def add_steps_arg(parser, steps, default):
    """--steps for an argparse parser. steps: every step name in run order; default: the daily set."""
    parser.add_argument("--steps", default=",".join(default), metavar="LIST",
                        help=f"steps to run, comma separated, from: {', '.join(steps)} "
                             f"(default: {','.join(default)})")


def parse_steps(text, steps):
    """The set of step names in a --steps value; ValueError for an unknown one."""
    wanted = {s.strip().lower() for s in str(text).split(",") if s.strip()}
    bad = wanted - set(steps)
    if bad:
        raise ValueError(f"unknown step(s) {', '.join(sorted(bad))}; choose from {', '.join(steps)}")
    if not wanted:
        raise ValueError("no steps given")
    return wanted


def parse_params(text):
    """A batch script's -p value: 'all' -> None, else a list of (parameter_num, channel or None).

    One number (29), or a comma list where an item may carry a channel after a colon (22:b), as the LOGOS
    Load page sends for FE3 and IE3: '29,32,22:b'.  ValueError for anything else."""
    text = str(text).strip()
    if text.lower() == "all":
        return None
    out = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        pnum, _, ch = item.partition(":")
        try:
            pnum = int(pnum)
        except ValueError:
            raise ValueError(f"bad parameter {item!r}: give a parameter_num, pnum:channel or 'all'") from None
        ch = ch.strip().lower() or None
        if pnum <= 0 or (ch is not None and not (ch.isalpha() and len(ch) <= 2)):
            raise ValueError(f"bad parameter {item!r}")
        if (pnum, ch) not in out:
            out.append((pnum, ch))
    if not out:
        raise ValueError("no parameters given")
    return out


def add_params_arg(parser):
    """-p/--params for an ingest script: the analytes its batch step recalculates (default all)."""
    parser.add_argument("-p", "--params", default="all", metavar="LIST",
                        help="batch step: 'all' (default), or parameter_nums comma separated, "
                             "each optionally with :channel (e.g. 29,32 or 22:b,114:c)")


def last_month_yymm(today=None):
    today = today or datetime.date.today()
    return (today.replace(day=1) - datetime.timedelta(days=1)).strftime("%y%m")


def gcupdate_yymm(gc_dir, start, all_data):
    """The YYMM gcupdate starts from: last month, or the range's month when that is earlier, or the
    first year folder of gc_dir for --all. gcupdate YYMM continues to the present."""
    yymm = last_month_yymm()
    if all_data:
        years = sorted(int(p.name) for p in Path(gc_dir).glob("[0-9][0-9]") if p.is_dir())
        years = sorted(years, key=lambda y: (y < 70, y))     # 98, 99, 00, 01, ...
        return f"{years[0]:02d}01" if years else yymm
    if start is None:
        return yymm
    return min(yymm, logos_dates.yymm(start), key=lambda m: (int(m[:2]) < 70, m))


def range_args(args, start, end):
    """The -s/-e (or --all) arguments that hand an ingest's range to its loader and batch."""
    return ["--all"] if args.all else logos_dates.range_cli_args(start, end)
