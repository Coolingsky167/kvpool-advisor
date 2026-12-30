"""The rounded suggestion must be an observed, legal, non-regressing point."""
from fractions import Fraction
from unittest import TestCase

from kvpool_advisor.recommendation import deployment_size, preferred_size
from kvpool_advisor.replay_advisor import _sample_rounded


def point(gib, external=88, hbm=0, feasible=True, meets=True, services=1):
    return dict(gib=gib, each_gib=gib / services, external_tokens=external, tokens=100, hbm_tokens=hbm,
                feasible=feasible, meets=meets, external_rate=external/(100-hbm) if hbm != 100 else None)


class RecommendationTests(TestCase):
    def test_registration_after_rounding_and_no_second_fixed_charge(self):
        self.assertEqual(preferred_size(Fraction(205), Fraction(3), False), (210, 8, 0))
        self.assertEqual(preferred_size(Fraction("6.5"), Fraction("0.5"), True), (10, 2, 2))
        self.assertEqual(preferred_size(Fraction("6.5"), Fraction("0.5"), False), (6.5, 0, 0))
        self.assertEqual(preferred_size(Fraction(1, 64), Fraction(1, 64), True), (Fraction(1, 64), 0, 0))
        self.assertEqual(preferred_size(Fraction(208), Fraction(4), True), (208, 8, 0))
        dist = dict(services=4, step_total_gib=4, current_total_gib=128, fixed_total_bytes=3*2**30)
        first, valid = point(212, services=4), point(216, services=4)
        rec = deployment_size([first, valid], first, dist, empty_stage=True)
        self.assertEqual((rec["first_gib"], rec["gib"], rec["each_gib"]), (212, 216, 54))
        self.assertEqual((rec["extra_total_gib"], rec["extra_each_gib"]), (88, 22))

    def test_no_extrapolation_over_capacity_constraints_or_an_external_hit_dip(self):
        dist = dict(services=1, step_total_gib=1, current_total_gib=224)
        first = point(213)
        for alternative, reason in [
            ([], "untested"),
            ([point(216, feasible=False)], "infeasible"),
            ([point(216, meets=False)], "regression"),
            ([point(216, 87)], "regression"),
            ([point(216, 0, hbm=100)], "regression"),
        ]:
            with self.subTest(reason=reason, alternative=alternative):
                rec = deployment_size([first, *alternative], first, dist, empty_stage=True)
                self.assertEqual((rec["gib"], rec["fallback"], rec["extra_total_gib"]), (213, reason, 0))
        # HBM changes the denominator. A lower absolute count can have a higher external hit rate.
        other = point(216, 45, hbm=50, meets=None)
        rec = deployment_size([first, other], first, dist, empty_stage=True, explore=True)
        self.assertEqual((rec["gib"], rec["external_rate"]), (216, .9))

    def test_automatic_samples_respect_work_limit_grid_and_host_constraints(self):
        measured = {200: point(200, 76), 208: point(208, 90, feasible=False), 212: point(212, 88)}
        _sample_rounded(measured, point, 214, Fraction(1), 4, 10, True)
        self.assertNotIn(216, measured)
        _sample_rounded(measured, point, 220, Fraction(1), 4, 40_000_000, True)
        self.assertNotIn(216, measured)
        _sample_rounded(measured, point, 220, Fraction(1), 4, 10, True)
        self.assertIn(216, measured)
