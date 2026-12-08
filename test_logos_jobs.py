from unittest import TestCase

import logos_jobs


class MeansJobPlanTest(TestCase):
    def tail(self, job):
        argv, what = logos_jobs.plan(job)
        self.assertTrue(argv[1].endswith('insitu_monthly_means_batch.py'))
        return argv[2:], what

    def test_one_analyte_of_a_cats_site(self):
        args, what = self.tail({'inst': 'smo_cats', 'action': 'means', 'parameter_num': 22})
        self.assertEqual(args, ['cats', 'smo', '-p', '22', '-i'])
        self.assertIn('parameter 22', what)

    def test_every_analyte_of_ie3(self):
        for pnum in (None, 0, ''):
            with self.subTest(pnum=pnum):
                args, what = self.tail({'inst': 'ie3-smo', 'action': 'means', 'parameter_num': pnum})
                self.assertEqual(args, ['ie3', '-i'])
                self.assertIn('every analyte', what)

    def test_means_is_for_in_situ_only(self):
        for inst in ('m4', 'fe3', 'bld1', None):
            with self.subTest(inst=inst), self.assertRaisesRegex(ValueError, 'in situ'):
                logos_jobs.plan({'inst': inst, 'action': 'means'})

    def test_bad_parameter_num(self):
        for pnum in ('cfc12', -3):
            with self.subTest(pnum=pnum), self.assertRaisesRegex(ValueError, 'parameter_num'):
                logos_jobs.plan({'inst': 'brw', 'action': 'means', 'parameter_num': pnum})

    def test_means_instruments_match_the_service(self):
        # The page ids must be the service's in situ PAGE_INSTS (logos_data_service), with their inst_nums.
        nums = {'ie3-smo': 236, 'brw': 239, 'sum': 240, 'nwr': 241, 'mlo': 242, 'smo_cats': 243, 'spo': 244}
        self.assertEqual({k: v['inst_num'] for k, v in logos_jobs.MEANS_INSTS.items()}, nums)

    def test_other_actions_unchanged(self):
        argv, _ = logos_jobs.plan({'inst': 'fe3', 'action': 'recalc', 'start_time': '2026-10-01'})
        self.assertEqual(argv[2:], ['--steps', 'batch', '-s', '2026-10-01 00:00:00'])


class AnalyteListTest(TestCase):
    """The Load page's analyte checkboxes: 'analytes' goes to the ingest script as -p (its batch step)."""

    def test_recalc_with_channels(self):
        argv, what = logos_jobs.plan({'inst': 'ie3-smo', 'action': 'recalc', 'start_time': '2026-11-01',
                                      'analytes': '22:B, 114:c,22:b'})
        self.assertEqual(argv[2:], ['--site', 'smo', '--steps', 'batch', '-s', '2026-11-01 00:00:00', '-p', '22:b,114:c'])
        self.assertIn('2 analytes', what)

    def test_reload_after_the_range(self):
        argv, _ = logos_jobs.plan({'inst': 'm4', 'action': 'reload', 'start_time': '2026-10-01',
                                   'end_time': '2026-10-31 23:59:59', 'analytes': '29,32'})
        self.assertEqual(argv[2:], ['--steps', 'load,batch', '-s', '2026-10-01 00:00:00', '-e', '2026-10-31 23:59:59',
                                    '-p', '29,32'])

    def test_none_is_every_analyte(self):
        for a in (None, ''):
            argv, _ = logos_jobs.plan({'inst': 'fe3', 'action': 'recalc', 'start_time': '2026-10-01', 'analytes': a})
            self.assertNotIn('-p', argv)

    def test_bad_lists(self):
        for a in ('cfc12', '22:b1', '0', 'all', ','):
            with self.subTest(a=a), self.assertRaises(ValueError):
                logos_jobs.plan({'inst': 'fe3', 'action': 'recalc', 'start_time': '2026-10-01', 'analytes': a})


class ParseParamsTest(TestCase):
    def test_forms(self):
        import ingest_common as ic
        self.assertIsNone(ic.parse_params('ALL'))
        self.assertEqual(ic.parse_params('29'), [(29, None)])
        self.assertEqual(ic.parse_params('29, 22:B,29'), [(29, None), (22, 'b')])
        self.assertEqual(ic.parse_params('5:cc'), [(5, 'cc')])


class PRSJobPlanTest(TestCase):
    """PRS (page id pr1): prs_ingest.py exports from GCwerks and loads the legacy hats tables; recalc = prs_recalc.py."""

    def test_fetch_is_the_daily_ingest(self):
        argv, _ = logos_jobs.plan({'inst': 'pr1', 'action': 'fetch'})
        self.assertTrue(argv[1].endswith('prs_ingest.py'))
        self.assertEqual(argv[2:], [])

    def test_reload_exports_and_loads(self):
        argv, _ = logos_jobs.plan({'inst': 'pr1', 'action': 'reload', 'start_time': '2026-10-01',
                                   'end_time': '2026-10-31 23:59:59', 'update_gcwerks': 1})
        self.assertEqual(argv[2:], ['--steps', 'update,export,load', '-s', '2026-10-01 00:00:00',
                                    '-e', '2026-10-31 23:59:59'])

    def test_recalc(self):
        argv, _ = logos_jobs.plan({'inst': 'pr1', 'action': 'recalc', 'start_time': '2026-10-01'})
        self.assertEqual(argv[2:], ['--steps', 'recalc', '-s', '2026-10-01 00:00:00'])

    def test_recalc_some_compounds(self):
        # the older single parameter_num, and the Load page's analytes list
        for job, p in (({'parameter_num': 29}, '29'), ({'analytes': '29,30'}, '29,30')):
            with self.subTest(job=job):
                argv, _ = logos_jobs.plan({'inst': 'pr1', 'action': 'recalc', 'start_time': '2026-10-01', **job})
                self.assertEqual(argv[-2:], ['-p', p])

    def test_reload_takes_no_analytes(self):
        with self.assertRaisesRegex(ValueError, 'no step that takes analytes'):
            logos_jobs.plan({'inst': 'pr1', 'action': 'reload', 'start_time': '2026-10-01', 'analytes': '29'})

    def test_recalib(self):
        argv, what = logos_jobs.plan({'inst': 'pr1', 'action': 'recalib', 'start_time': '2026-10-01',
                                      'end_time': '2026-10-31 23:59:59', 'analytes': '29,30'})
        self.assertEqual(argv[2:], ['--steps', 'recalib', '-s', '2026-10-01 00:00:00', '-e', '2026-10-31 23:59:59',
                                    '-p', '29,30'])
        self.assertTrue(what.startswith('recalib 2 analytes'))

    def test_recalib_is_prs_only(self):
        with self.assertRaisesRegex(ValueError, 'no recalib jobs'):
            logos_jobs.plan({'inst': 'm4', 'action': 'recalib', 'start_time': '2026-10-01'})

    def test_steps_are_prs_ingest_steps(self):
        import prs_ingest
        self.assertTrue(set(logos_jobs.INSTS['pr1']['reload']) <= set(prs_ingest.STEPS))


class PRSIngestCommandsTest(TestCase):
    """prs_ingest.py hands its range to the Perseus_Scripts export and loader."""

    def setUp(self):
        from unittest import mock
        import prs_ingest
        self.p = prs_ingest
        patch = mock.patch.object(prs_ingest, 'prs_script', lambda name: ['python', name])      # no Perseus_Scripts here
        patch.start()
        self.addCleanup(patch.stop)

    def args(self, start, end):
        import pandas as pd
        return {step: argv[2:] for step, argv in self.p.commands({'export', 'load'}, pd.Timestamp(start),
                                                                  pd.Timestamp(end) if end else None, '2610')}

    def test_bounded_range(self):
        self.assertEqual(self.args('2026-10-01', '2026-10-31 23:59:59'),
                         {'export': ['2610', '-e', '2026-10-31 23:59:59'], 'load': ['2610', '-e', '2026-10-31 23:59:59']})

    def test_open_end_month_start_is_yymm(self):
        self.assertEqual(self.args('2026-11-01', None), {'export': ['2611'], 'load': ['2611']})

    def test_recalib_one_run_per_compound(self):
        import pandas as pd
        cmds = self.p.commands({'recalib'}, pd.Timestamp('2026-11-01'), None, '2611', [29, 30])
        self.assertEqual([argv[1:] for _, argv in cmds],
                         [['prs_recalc.py', '--recalibrate', '-s', '2026-11-01 00:00:00', '-p', str(p), '-i', '--no-lock']
                          for p in (29, 30)])

    def test_exact_start(self):
        self.assertEqual(self.args('2026-10-15 06:00', None)['load'], ['2026-10-15 06:00:00'])
