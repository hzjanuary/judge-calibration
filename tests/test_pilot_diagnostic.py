import copy
import io
import json
import unittest
from contextlib import redirect_stdout

from pilot_diagnostic import ARCHIVE, THRESHOLDS, diagnose, main


class PilotDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.archive = json.loads(ARCHIVE.read_text(encoding="utf-8"))

    def test_replay_fit(self):
        result = diagnose(self.archive)
        self.assertEqual(result["train_pairs"], 8)
        self.assertEqual(result["dev_pairs"], 4)
        self.assertEqual(result["fitted_temperature"], 8.)
        self.assertAlmostEqual(result["train_nll_unscaled"], 1.675343395197, places=11)
        self.assertAlmostEqual(result["train_nll_fitted"], .403805941217, places=11)

    def test_family_influence(self):
        result = diagnose(self.archive)
        families = {r["family"]: r for r in result["train_families"]}
        self.assertEqual({k: v["temperature_without_family"] for k, v in families.items()},
                         dict(sum=.25, sort=8., uppercase=8., count=8.))
        self.assertEqual(families["sum"]["correct"], 0)
        self.assertAlmostEqual(families["sum"]["nll_unscaled"], 6.696858752533, places=11)
        self.assertAlmostEqual(families["sum"]["nll_fitted"], 1.197511808884, places=11)
        for name in ("sort", "uppercase", "count"):
            row = families[name]
            self.assertEqual(row["correct"], 2)
            self.assertGreater(row["nll_fitted"], row["nll_unscaled"])

    def test_dev_degenerate_curve(self):
        result = diagnose(self.archive)
        self.assertEqual(result["selected_threshold"], .5)
        self.assertEqual(result["dev_correct"], 4)
        self.assertAlmostEqual(result["dev_min_confidence"], .961893381188, places=11)
        self.assertEqual(result["dev_distinct_operating_points"], 1)
        self.assertEqual([r["threshold"] for r in result["dev_curve"]], list(THRESHOLDS))
        self.assertTrue(all(r["coverage"] == 1. and r["selective_risk"] == 0.
                            for r in result["dev_curve"]))

    def test_test_split_never_used(self):
        expected = diagnose(self.archive)
        archive = copy.deepcopy(self.archive)
        del archive["splits"]["test"]
        archive["test"] = "unreadable"
        self.assertEqual(diagnose(archive), expected)

    def test_reject_duplicate_id_and_family_overlap(self):
        archive = copy.deepcopy(self.archive)
        archive["splits"]["dev"][0]["id"] = archive["splits"]["train"][0]["id"]
        with self.assertRaises(ValueError):
            diagnose(archive)
        archive = copy.deepcopy(self.archive)
        archive["splits"]["dev"][0]["family"] = archive["splits"]["train"][0]["family"]
        with self.assertRaises(ValueError):
            diagnose(archive)

    def test_reject_inconsistent_archive_metadata(self):
        for key, value in (("temperature", 16.), ("threshold", .9)):
            archive = copy.deepcopy(self.archive)
            archive[key] = value
            with self.assertRaises(ValueError):
                diagnose(archive)

    def test_cli_deterministic(self):
        first, second = io.StringIO(), io.StringIO()
        with redirect_stdout(first):
            main([])
        with redirect_stdout(second):
            main([])
        self.assertEqual(first.getvalue(), second.getvalue())
        self.assertEqual(json.loads(first.getvalue()), diagnose(self.archive))


if __name__ == "__main__":
    unittest.main()
