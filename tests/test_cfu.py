"""Pure standard-library unit tests for colonyvision.cfu."""

import unittest

from colonyvision.cfu import CfuStatus, calculate_cfu, classify_count


class TestCfuCalculation(unittest.TestCase):
    def test_valid_range_formula_and_status(self) -> None:
        result = calculate_cfu(count=125, dilution_factor=1e-4, plated_volume_ml=0.1)
        self.assertEqual(result.status, CfuStatus.VALID)
        self.assertIsNone(result.warning)
        self.assertAlmostEqual(result.cfu_per_ml, 1.25e7, places=4)
        self.assertEqual(result.scientific_notation, "1.25e+07")

    def test_boundary_lower_tftc_and_valid(self) -> None:
        res_29 = calculate_cfu(count=29, dilution_factor=1e-3, plated_volume_ml=0.1)
        self.assertEqual(res_29.status, CfuStatus.TFTC)
        self.assertIsNotNone(res_29.warning)

        res_30 = calculate_cfu(count=30, dilution_factor=1e-3, plated_volume_ml=0.1)
        self.assertEqual(res_30.status, CfuStatus.VALID)
        self.assertIsNone(res_30.warning)

    def test_boundary_upper_valid_and_tntc(self) -> None:
        res_300 = calculate_cfu(count=300, dilution_factor=1e-4, plated_volume_ml=0.1)
        self.assertEqual(res_300.status, CfuStatus.VALID)
        self.assertIsNone(res_300.warning)

        res_301 = calculate_cfu(count=301, dilution_factor=1e-4, plated_volume_ml=0.1)
        self.assertEqual(res_301.status, CfuStatus.TNTC)
        self.assertIsNotNone(res_301.warning)

    def test_zero_colonies(self) -> None:
        result = calculate_cfu(count=0, dilution_factor=1e-2, plated_volume_ml=0.1)
        self.assertEqual(result.status, CfuStatus.TFTC)
        self.assertEqual(result.cfu_per_ml, 0.0)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            calculate_cfu(count=-1, dilution_factor=1e-4, plated_volume_ml=0.1)
        with self.assertRaises(ValueError):
            calculate_cfu(count=50, dilution_factor=0.0, plated_volume_ml=0.1)
        with self.assertRaises(ValueError):
            calculate_cfu(count=50, dilution_factor=-1e-4, plated_volume_ml=0.1)
        with self.assertRaises(ValueError):
            calculate_cfu(count=50, dilution_factor=1e-4, plated_volume_ml=0.0)
        with self.assertRaises(ValueError):
            classify_count(count=True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
