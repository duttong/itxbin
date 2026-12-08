#!/usr/bin/env python

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import argparse
import pandas as pd
import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess
from datetime import datetime, timedelta
import time

import ingest_common
import logos_dates
from logos_instruments import M4_Instrument


def main():
    parser = argparse.ArgumentParser(
        description="Process M4 data and optionally plot results"
    )
    parser.add_argument(
        '-p', '--parameter-num',
        type=str,  # Change to str to allow "all"
        required=True,
        help="Parameter number, a comma list of them, or 'all' to process all analytes"
    )
    logos_dates.add_range_args(parser, ('--start-date',), ('--end-date',))
    parser.add_argument(
        '-f', '--figures',
        action='store_true',
        help="Show figures if provided, otherwise no figures"
    )
    parser.add_argument(
        '-i', '--insert',
        action='store_true',
        help="Insert mole fractions into the database if provided"
    )
    args = parser.parse_args()

    m4 = M4_Instrument()

    try:
        start, end = logos_dates.resolve(args, inst_start=m4.start_date)
    except ValueError as e:
        parser.error(str(e))
    args.start_date, args.end_date = logos_dates.sql(start), logos_dates.sql(end)
    print(f"Range: {args.start_date} to {args.end_date}")

    t0 = time.time()

    CFC113_PAIR = {32, 178}  # handled together via deconvolution

    try:
        wanted = ingest_common.parse_params(args.parameter_num)
    except ValueError as e:
        parser.error(str(e))

    if wanted is None or len(wanted) > 1:
        # Every analyte, or a list of them (the LOGOS Load page): CFC-113 and CFC-113a once, together, at the end
        pnums = ([int(p) for p in m4.analytes.values()] if wanted is None else [p for p, _ in wanted])
        inv = {int(v): k for k, v in m4.analytes.items()}
        unknown = [p for p in pnums if p not in inv]
        if unknown:
            parser.error(f"not M4 analytes: {', '.join(map(str, unknown))}")
        for pnum in dict.fromkeys(pnums):
            if pnum in CFC113_PAIR:
                continue
            print(f"Processing analyte: {inv[pnum]} (Parameter {pnum})")
            df = m4.load_data(
                pnum=pnum,
                start_date=args.start_date,
                end_date=args.end_date
            )
            if df.empty:
                continue
            df = m4.calc_mole_fraction(df)
            if args.insert:
                m4.upsert_mole_fractions(df)
                m4.upsert_calibrations(df, pnum)

        if CFC113_PAIR & set(pnums):
            # CFC-113 and CFC-113a require joint deconvolution
            print("Processing CFC-113 (32) and CFC-113a (178) pair via deconvolution")
            df_pair = m4.load_data_cfc113a(
                start_date=args.start_date,
                end_date=args.end_date
            )
            if not df_pair.empty:
                df_pair = m4.calc_mole_fraction_cfc113a(df_pair)
                if args.insert:
                    m4.upsert_cfc113a_pair(df_pair)
                    m4.upsert_cfc113a_calibrations(df_pair)

        print(f"Processing complete for {'all analytes' if wanted is None else f'{len(pnums)} analytes'}. "
              f"Total time: {time.time() - t0:.2f} seconds")
        return
    else:
        pnum = wanted[0][0]

        # CFC-113 or CFC-113a: use joint deconvolution
        if pnum in CFC113_PAIR:
            print(f"Processing CFC-113 (32) and CFC-113a (178) pair via deconvolution")
            df_pair = m4.load_data_cfc113a(
                start_date=args.start_date,
                end_date=args.end_date
            )
            if df_pair.empty:
                return
            df_pair = m4.calc_mole_fraction_cfc113a(df_pair)
            if args.insert:
                m4.upsert_cfc113a_pair(df_pair)
                m4.upsert_cfc113a_calibrations(df_pair)
            print(f"Done. Total time: {time.time() - t0:.2f} seconds")
            return

        # All other single parameters
        df = m4.load_data(
            pnum=pnum,
            start_date=args.start_date,
            end_date=args.end_date
        )
        if df.empty:
            return

        df = m4.calc_mole_fraction(df)

        analytes = m4.analytes
        inv = {int(v): k for k, v in analytes.items()}
        title_text = f"{inv.get(pnum, 'Unknown')} ({pnum})"
        COLOR_MAP = {
            1: "#1f77b4",  # Flask
            4: "#ff7f0e",  # Other
            5: "#2ca02c",  # PFP
            6: "#dd89f9",  # Zero
            7: "#c7811b",  # Tank
            8: "#505c5c",  # Standard
        }

        colors = df['run_type_num'].map(COLOR_MAP).fillna('gray')
        #colors = df['port_color']
        run_map = {v: k for k, v in m4.run_type_num().items()}
        legend_handles = [
            mpatches.Patch(color=col, label=run_map[rt])
            for rt, col in COLOR_MAP.items()
            if isinstance(rt, int) and rt in run_map
        ]

        if args.insert:
            m4.upsert_mole_fractions(df)
            m4.upsert_calibrations(df, pnum)
            print(f"Inserted mole fractions for parameter {pnum} into the database. Total time: {time.time() - t0:.2f} seconds")

        if args.figures:
            fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10, 12))
            fig.suptitle(title_text, fontsize=16)

            ax1.set_title("Area vs Analysis DateTime")
            ax1.set_xlabel("Analysis DateTime")
            ax1.set_ylabel("Area")
            ax1.xaxis.set_tick_params(rotation=45)
            ax1.grid(True)
            ax1.scatter(
                df['analysis_datetime'],
                df['area'],
                c=colors,
                marker='o', linewidths=0, alpha=0.8,
                label="Raw area"
            )
            color_cycle = ['red', 'green']
            for i, (_, grp) in enumerate(df.groupby('run_time')):
                ax1.plot(
                    grp['analysis_datetime'],
                    grp['smoothed'],
                    color=color_cycle[i % 2],
                    linewidth=1
                )
            ax1.legend(handles=legend_handles, title="Run Types")

            ax2.set_title("Normalized Area")
            ax2.set_xlabel("Analysis DateTime")
            ax2.set_ylabel("Mole Fraction")
            ax2.grid(True)
            ax2.scatter(
                df['analysis_datetime'],
                df['mole_fraction'],
                c=colors,
                marker='o', linewidths=0, alpha=0.8,
                label="Mole Fraction"
            )
            ax2.legend(handles=legend_handles, title="Run Types")

            fig.tight_layout(rect=[0, 0, 1, 0.95])
            plt.show()
        else:
            #print(df.tail(10).to_string(index=False))
            pass


if __name__ == '__main__':
    main()
