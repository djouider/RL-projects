import tempfile
import unittest
from pathlib import Path

from traffic_control.runner import save_results


class SaveResultsTests(unittest.TestCase):
    def test_summarizes_numeric_fields_only(self):
        rows = [
            {"seed": 1, "avg_wait": 4.0, "controller": "fixed_time"},
            {"seed": 2, "avg_wait": 6.0, "controller": "fixed_time"},
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            summary = save_results(rows, Path(temp_dir) / "results.csv")
        self.assertEqual(summary["avg_wait"], {"mean": 5.0, "std": 1.0})
        self.assertNotIn("controller", summary)
        self.assertNotIn("seed", summary)

    def test_rejects_empty_result_set(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "empty result set"):
                save_results([], Path(temp_dir) / "results.csv")


if __name__ == "__main__":
    unittest.main()
