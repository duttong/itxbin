"""The Data view's multi-month spans (run id YYYY-MM..YYYY-MM) in logos_data_service.run_range."""
from types import SimpleNamespace
from unittest import TestCase, main

import logos_data_service as s

IE3, PRS, M4 = (SimpleNamespace(inst_id=i) for i in ('ie3', 'prs', 'm4'))


class SpanTest(TestCase):
    def test_month(self):
        self.assertEqual(s.run_range(IE3, '2026-02'), ('2026-02-01 00:00:00', '2026-02-28 23:59:59'))

    def test_span_both_months_included(self):
        self.assertEqual(s.run_range(PRS, '2025-11..2026-02'), ('2025-11-01 00:00:00', '2026-02-28 23:59:59'))
        self.assertEqual(s.span_months('2025-11..2026-02'), 4)

    def test_cap_and_order(self):
        s.run_range(IE3, '2026-01..2026-12')
        with self.assertRaisesRegex(ValueError, 'at most 12'):
            s.run_range(IE3, '2025-12..2026-12')
        with self.assertRaisesRegex(ValueError, 'after the last'):
            s.run_range(IE3, '2026-03..2026-01')

    def test_weeks_are_not_spans(self):
        self.assertFalse(s.is_week(IE3, '2026-01..2026-03'))
        self.assertEqual(s.span_months('2026-01-05'), 0)

    def test_runs_are_not_months(self):
        with self.assertRaises(ValueError):
            s.run_range(M4, '2026-01..2026-03')


if __name__ == '__main__':
    main()
