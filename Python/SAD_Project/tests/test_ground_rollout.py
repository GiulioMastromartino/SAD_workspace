"""Regression checks for the native PID forecast on one matched mission."""
import unittest

import numpy as np

from SAD_Project.diagnostics.compare_ground_outer_p import run_chunk


class GroundRolloutTest(unittest.TestCase):
    def test_zero_horizon_and_active_forecast(self):
        for estimate, estimated_rate in [(False, False), (True, False), (True, True)]:
            with self.subTest(estimate=estimate, estimated_rate=estimated_rate):
                def run(mode, lead):
                    return run_chunk((estimate, mode, 0, 1, 700000, 200., 1.,
                                      lead, estimated_rate))[2]

                baseline = run(5, 0.)
                zero = run(6, 0.)
                for field in baseline:
                    np.testing.assert_array_equal(baseline[field], zero[field])
                forecast = run(6, 1.6)
                self.assertEqual(forecast['failed'][0], 0)
                self.assertEqual(forecast['reached_track'][0], 1)
                self.assertTrue(np.isfinite(forecast['ground_pass_r95_m']).all())
                if estimate:
                    geometry = run(5, 1.6)
                    self.assertFalse(np.array_equal(geometry['ground_pass_r95_m'],
                                                    forecast['ground_pass_r95_m']))
