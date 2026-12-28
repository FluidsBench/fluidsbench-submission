from __future__ import annotations

import math
import unittest

import numpy as np

from reference.ground_wing import metrics as m


class FieldMetricTests(unittest.TestCase):
    def test_perfect_prediction_is_zero(self):
        t = np.random.default_rng(0).normal(size=(50, 3))
        self.assertEqual(m.l2_sums(t, t).percent(), 0.0)

    def test_chunks_are_additive(self):
        rng = np.random.default_rng(1)
        t, p, w = rng.normal(size=100), rng.normal(size=100), rng.uniform(0.1, 1, 100)
        whole = m.l2_sums(p, t, w)
        parts = m.l2_sums(p[:37], t[:37], w[:37]) + m.l2_sums(p[37:], t[37:], w[37:])
        self.assertAlmostEqual(whole.percent(), parts.percent(), places=12)
        self.assertEqual(parts.count, 100)

    def test_vector_error_is_componentwise(self):
        # Same magnitude, opposite direction: the error is not zero.
        t = np.array([[1.0, 0.0, 0.0]])
        self.assertAlmostEqual(m.l2_sums(-t, t).percent(), 200.0)

    def test_non_finite_prediction_fails(self):
        with self.assertRaises(m.GroundWingMetricError):
            m.require_finite("cp", np.array([1.0, np.nan]), (2,))
        with self.assertRaises(m.GroundWingMetricError):
            m.require_finite("cp", np.array([1.0]), (2,))


class R2Tests(unittest.TestCase):
    def test_identity_line_not_correlation(self):
        t = np.array([1.0, 2.0, 3.0, 4.0])
        p = 2.0 * t  # perfectly correlated, but off the identity line
        self.assertLess(m.identity_r2(t, p), 0.0)
        self.assertEqual(m.identity_r2(t, t), 1.0)


class ProfileTests(unittest.TestCase):
    def series(self):
        # Two segments around an unsupported gap between 2 and 5.
        return {
            "station_id": "s",
            "coordinate": [0.0, 1.0, 2.0, 5.0, 6.0],
            "segments": [
                {"emitted_index_start": 0, "emitted_index_stop": 3},
                {"emitted_index_start": 3, "emitted_index_stop": 5},
            ],
            "value": [1.0, 2.0, 3.0, 4.0, 5.0],
        }

    def test_weights_do_not_bridge_the_gap(self):
        w = m.series_weights(self.series())
        # Segment 1 length 2, segment 2 length 1; nothing for the 3 m gap.
        np.testing.assert_allclose(w * 3.0, [0.5, 1.0, 0.5, 0.5, 0.5])

    def test_perfect_profile_r2_is_one(self):
        s = self.series()
        total = m.sum_profiles([m.profile_sums(s, np.array(s["value"]))] * 2)
        self.assertEqual(total.r2(), 1.0)

    def test_incomplete_profile_fails(self):
        with self.assertRaises(m.GroundWingMetricError):
            m.profile_sums(self.series(), np.array([1.0, 2.0]))


class ForceTests(unittest.TestCase):
    def test_flat_plate_pressure_force(self):
        # One unit-area face with outward normal -z and Cp = 1 gives Cl = +1.
        forces = m.surface_forces(
            np.array([1.0]),
            np.zeros((1, 3)),
            np.array([[0.0, 0.0, -1.0]]),
            np.array([1.0]),
            np.array([[1.0, 0.0, 0.0]]),
            (0.0, 0.0, 0.0),
            1.0,
        )
        self.assertAlmostEqual(forces["cl"], 1.0)
        self.assertAlmostEqual(forces["cd"], 0.0)
        # Lift at x = +1 behind the reference point gives a nose-down moment.
        self.assertAlmostEqual(forces["c_pitch"], -1.0)

    def test_shear_uses_dynamic_pressure(self):
        forces = m.surface_forces(
            np.array([0.0]),
            np.array([[m.Q_INF_PA, 0.0, 0.0]]),
            np.array([[0.0, 0.0, 1.0]]),
            np.array([1.0]),
            np.zeros((1, 3)),
            (0.0, 0.0, 0.0),
            1.0,
        )
        self.assertTrue(math.isclose(forces["cd"], 1.0))


if __name__ == "__main__":
    unittest.main()
