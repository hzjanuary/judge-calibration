import copy
import json
import unittest

from verify_pilot import ARCHIVE, verify


class VerifyPilotTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads(ARCHIVE.read_text(encoding="utf-8"))

    def test_archive_replay(self):
        summary = verify(self.report)
        self.assertEqual(summary["pairs"], 20)
        self.assertEqual(summary["forward_passes"], 40)
        self.assertEqual(summary["temperature"], 8.)
        self.assertEqual(summary["threshold"], .5)
        self.assertAlmostEqual(summary["median_forward_s"], .06196, places=5)
        self.assertAlmostEqual(summary["ab_mass_min"], .999752, places=6)
        self.assertAlmostEqual(summary["ab_mass_mean"], .999992, places=6)

    def test_pinned_seed_and_model(self):
        for key, value in (("seed", 2), ("revision", "fake"), ("per_family", True)):
            with self.subTest(key=key):
                report = copy.deepcopy(self.report)
                report[key] = value
                with self.assertRaises(ValueError):
                    verify(report)

    def test_cohort_missing_extra_or_reordered(self):
        for rows in ([], self.report["splits"]["train"][:-1],
                     list(reversed(self.report["splits"]["train"]))):
            report = copy.deepcopy(self.report)
            report["splits"]["train"] = rows
            with self.assertRaises(ValueError):
                verify(report)

    def test_reject_label_mutation(self):
        self.report["splits"]["test"][0]["gold"] = (
            "B" if self.report["splits"]["test"][0]["gold"] == "A" else "A")
        with self.assertRaises(ValueError):
            verify(self.report)

    def test_invalid_pair_measurements(self):
        for key, value in (("x", float("nan")), ("y", True),
                           ("latency_s", [0., 1.]), ("latency_s", [1.]),
                           ("ab_token_mass", [1., 1.01])):
            with self.subTest(key=key):
                report = copy.deepcopy(self.report)
                report["splits"]["dev"][0][key] = value
                with self.assertRaises(ValueError):
                    verify(report)

    def test_reject_cached_metric_corruption(self):
        for method, key, value in (("sym", "accuracy", .75),
                                   ("selective", "n", True),
                                   ("calibrated", "brier", .008)):
            with self.subTest(method=method, key=key):
                report = copy.deepcopy(self.report)
                report["test"][method][key] = value
                with self.assertRaises(ValueError):
                    verify(report)

    def test_reject_archived_fit_mutation(self):
        self.report["threshold"] = .9
        with self.assertRaises(ValueError):
            verify(self.report)


if __name__ == "__main__":
    unittest.main()
