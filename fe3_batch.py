#! /usr/bin/env python

import pandas as pd
import argparse
import time
from datetime import datetime


import ingest_common
import logos_dates
from logos_instruments import FE3_Instrument

class FE3_batch(FE3_Instrument):
    
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.t0 = time.time()
    
    def update_cal_curves(self):
        pass
    
    def update_runs(self, pnum, channel=None, start_date=None, end_date=None, verbose=False):
        """ Calculates mole_fraction for a range of dates.
            Updates the ng_mole_fractions table """
        
        EXCLUDE_PORT = 9   # no need to calculate mf for the "Push port"
        
        gas = self.analytes_inv[pnum]
        if channel is None:
            rows = self.doquery(
                f"SELECT channel FROM hats.analyte_list WHERE inst_num = {self.inst_num} AND param_num = {pnum} LIMIT 1"
            )
            channel = rows[0]['channel'] if rows else None
                
        df = self.load_data(
            pnum=pnum,
            channel=channel,
            start_date=start_date,
            end_date=end_date
        )
        if df.empty:
            return pd.DataFrame()
        
        if verbose:
            print(f'Finished loading data. elapsed time: {time.time() - self.t0:.2f} seconds')

        df = df.loc[df['port'] != EXCLUDE_PORT].copy()
        df = self.calc_mole_fraction(df)
        df.loc[df['height'] == 0, 'mole_fraction'] = 0     # set mole_fraction to 0 if height = 0

        if verbose:
            print(f'Finished calculating mole fractions. elapsed time: {time.time() - self.t0:.2f} seconds')

        return df
    
    def main(self):
        parser = argparse.ArgumentParser(
            description="Process FE3 data and optionally plot results"
        )
        parser.add_argument(
            '-p', '--parameter-num',
            type=str,  # Change to str to allow "all"
            required=True,
            help="Parameter number, 'all', or a comma list of pnum[:channel] (e.g. 22:c,114:a)"
        )
        parser.add_argument(
            '-c', '--channel',
            type=str,
            required=False,
            help="GC Channel (a, b, c)"
        )
        logos_dates.add_range_args(parser, ('--start-date',), ('--end-date',))
        parser.add_argument(
            '-i', '--insert',
            action='store_true',
            help="Insert mole fractions into the HATS database."
        )
        args = parser.parse_args()

        try:
            start, end = logos_dates.resolve(args, inst_start=self.start_date)
        except ValueError as e:
            parser.error(str(e))
        args.start_date, args.end_date = logos_dates.sql(start), logos_dates.sql(end)
        print(f"Range: {args.start_date} to {args.end_date}")

        try:
            wanted = ingest_common.parse_params(args.parameter_num)
        except ValueError as e:
            parser.error(str(e))

        if wanted is None or len(wanted) > 1:
            # Every analyte, or a list of them (pnum:channel, from the LOGOS Load page)
            sql = f"SELECT param_num, channel, display_name FROM hats.analyte_list WHERE inst_num = {self.inst_num};"
            adf = pd.DataFrame(self.doquery(sql))
            names = {(int(r.param_num), r.channel): r.display_name for r in adf.itertuples(index=False)}
            if wanted is None:
                todo = list(names)
            else:
                todo = []
                for pnum, ch in wanted:
                    ch = ch or args.channel
                    if ch is None:
                        todo += [k for k in names if k[0] == pnum]       # every channel the analyte has
                    else:
                        todo.append((pnum, ch))
                unknown = [f"{p}:{c}" if c else str(p) for p, c in wanted
                           if not any(k[0] == p and (c is None or k[1] == c) for k in names)]
                if unknown:
                    parser.error(f"not FE3 analytes: {', '.join(unknown)}")
            for pnum, ch in dict.fromkeys(todo):
                gas = names.get((pnum, ch), pnum)
                print(f"Processing analyte: {gas} (Parameter {pnum} channel {ch})")

                df = self.update_runs(pnum, channel=ch, start_date=args.start_date, end_date=args.end_date)
                if args.insert and not df.empty:
                    self.upsert_mole_fractions(df)
                    self.upsert_calibrations(df, pnum)

            print(f"Processing complete for {'all analytes' if wanted is None else f'{len(todo)} analytes'}. "
                  f"Total time: {time.time() - self.t0:.2f} seconds")
        else:
            # Process a single parameter
            pnum = wanted[0][0]
            gas = self.analytes_inv[pnum]
            ch = wanted[0][1] or args.channel

            df = self.update_runs(pnum, channel=ch, start_date=args.start_date, end_date=args.end_date)
            #sub = df[['analysis_num', 'run_time', 'analysis_datetime', 'port_info', 'mole_fraction', 'coef0', 'coef1', 'coef2']]
            #print(sub.loc[sub['run_time'] == '2023-11-02 15:13:59'])
            if args.insert and not df.empty:
                self.upsert_mole_fractions(df)
                self.upsert_calibrations(df, pnum)

            print(f"Processing complete for {df.shape[0]} rows. Total time: {time.time() - self.t0:.2f} seconds")  
        
if __name__ == "__main__":
    fe3 = FE3_batch()
    fe3.main()