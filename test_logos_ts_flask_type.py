"""The Timeseries view's flask type (glass / steel) helpers in logosdata/logos_timeseries_web.py."""
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logosdata'))
import logos_timeseries_web as tsweb  # noqa: E402


def rows():
    """Two CGO pairs (one glass, one mixed), a steel BRW pair and a MLO PFP sample."""
    return pd.DataFrame({
        'site':           ['CGO', 'CGO', 'CGO', 'CGO', 'BRW', 'BRW', 'MLO_PFP'],
        'sample_id':      ['g1', 'g2', 'g3', 's1', 's2', 's3', '3001-01'],
        'pair_id_num':    [1, 1, 2, 2, 3, 3, 0],
        'run_type_num':   [1, 1, 1, 1, 1, 1, 5],
        'sample_datetime': pd.to_datetime(['2026-01-02', '2026-01-02', '2026-01-15', '2026-01-15',
                                           '2026-01-03', '2026-01-03', '2026-01-04']),
        'mole_fraction':  [10.0, 12.0, 20.0, 30.0, 5.0, 7.0, 1.0],
        'rejected':       [0] * 7,
    })


FT = {'g1': 'G', 'g2': 'G', 'g3': 'G', 's1': 'S', 's2': 'S', 's3': 'S', '3001-01': 'G'}


class FlaskTypeTests(unittest.TestCase):
    def test_codes(self):
        self.assertEqual([tsweb.ft_code(t) for t in ('G', 'S', 'SA', 'S85', 'SG', None, '')],
                         ['G', 'S', 'S', 'S', 'S', None, None])
        self.assertEqual(tsweb.ft_join(['G', 'G']), 'G')
        self.assertEqual(tsweb.ft_join(['G', 'S']), 'M')
        self.assertIsNone(tsweb.ft_join(['G', None]))
        self.assertEqual(tsweb.ft_of_ids('s2|s3', FT), 'S')

    def test_sample_ft_pfp_is_never_a_flask(self):
        df = rows()
        ft = tsweb.ng_sample_ft(df, FT).tolist()
        self.assertEqual(ft, ['G', 'G', 'G', 'S', 'S', 'S', 'P'])      # the PFP id is in FT, but a PFP stays 'P'

    def test_pair_means_by_type(self):
        df = rows()
        df['ft'] = tsweb.ng_sample_ft(df, FT)
        self.assertTrue(tsweb.ft_mixed(df))
        ts = type('W', (), {'build_datasets': lambda self, d, show_flagged=True: tsweb.lts.TimeseriesWidget.build_datasets(
            type('I', (), {'instrument': type('N', (), {'inst_num': 193})()})(), d, show_flagged=show_flagged)})()
        sets = tsweb.pair_sets(ts, df, ts.build_datasets(df))
        by = lambda s: dict(zip(zip(s['site'], s['ft']), s['y']))
        self.assertEqual(by(sets['pair']), {('CGO', 'G'): 11.0, ('CGO', 'M'): 25.0, ('BRW', 'S'): 6.0, ('MLO_PFP', 'P'): 1.0})
        # glass only: the mixed pair keeps its glass flask, BRW (steel) drops out; a PFP site is left to 'pair'
        g = sets['pair_G']
        self.assertEqual(set(g['ft']), {'G'})
        self.assertNotIn('MLO_PFP', g['site'])
        self.assertEqual(sorted(y for s, y in zip(g['site'], g['y']) if s == 'CGO'), [11.0, 20.0])
        self.assertNotIn('BRW', g['site'])
        s = sets['pair_S']
        self.assertEqual([(a, y) for a, y in zip(s['site'], s['y']) if a != 'MLO_PFP'], [('BRW', 6.0), ('CGO', 30.0)])

    def test_binned_means_by_type(self):
        pairs = pd.DataFrame({'site': ['CGO', 'CGO', 'CGO', 'BRW'],
                              'sample_datetime': pd.to_datetime(['2026-01-02', '2026-01-15', '2026-01-20', '2026-01-03']),
                              'pair_avg': [11.0, 25.0, 40.0, 6.0], 'ft': ['G', 'M', 'S', 'S']})
        out = tsweb.binned_by_type(pairs, 'sample_datetime', 'pair_avg')
        mon = lambda k: dict(zip(out[k]['site'], out[k]['y']))
        self.assertEqual(mon('monthly'), {'BRW': 6.0, 'CGO': 25.333333})
        self.assertEqual(mon('monthly_G'), {'CGO': 11.0})                 # a stored mixed pair average is in neither
        self.assertEqual(mon('monthly_S'), {'BRW': 6.0, 'CGO': 40.0})

    def test_no_variants_without_both_types(self):
        pairs = pd.DataFrame({'site': ['BRW'], 'sample_datetime': pd.to_datetime(['2026-01-03']),
                              'pair_avg': [6.0], 'ft': ['S']})
        self.assertEqual(set(tsweb.binned_by_type(pairs, 'sample_datetime', 'pair_avg')), {'tenday', 'monthly'})


if __name__ == '__main__':
    unittest.main()
