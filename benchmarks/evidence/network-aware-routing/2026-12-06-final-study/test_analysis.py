# SPDX-License-Identifier: Apache-2.0
import json
import unittest

import analyze
import experiments


class EvidenceChecks(unittest.TestCase):
    def test_bursts_preserve_requests_and_use_fourfold_on_rate(self):
        p = dict(n=100, seed=601, output="mixed", sharing=90, rate=2, scenario="poisson")
        ordinary = experiments.workload(p)
        burst = experiments.workload(dict(p, scenario="bursty"))
        for a, b in zip(ordinary, burst):
            self.assertEqual(a["hash_ids"], b["hash_ids"])
            self.assertEqual(a["output_length"], b["output_length"])
            self.assertLess(b["timestamp"] % 8000, 2000)
        self.assertTrue(all(a["timestamp"] < b["timestamp"] for a, b in zip(burst, burst[1:])))

    def test_prompt_mix_geometry_and_output_totals(self):
        rows = experiments.workload(dict(n=100, seed=601, output="mixed", sharing=90,
                                         rate=2, scenario="prompt_mix"))
        self.assertEqual(sum(r["input_length"] == 4096 for r in rows), 50)
        self.assertEqual(sum(r["output_length"] == 64 for r in rows), 50)
        self.assertTrue(all(len(r["hash_ids"]) * 512 == r["input_length"] for r in rows))

    def test_overlapping_transfer_intervals_are_not_double_counted(self):
        self.assertEqual(analyze.intervals_busy([(0, 10), (5, 15), (17, 20), (7, 8)]), 18)

    def test_pairing_rejects_different_traces(self):
        baseline = dict(campaign="x", scenario="poisson", sharing=0, output="short",
                        mode="destination_missing", load=.9, rate=1, seed=1, prefill=8,
                        decode=4, n=100, weight=0, contention=True,
                        fingerprint=dict(trace_sha256="a"))
        candidate = dict(baseline, weight=1, fingerprint=dict(trace_sha256="b"))
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            analyze.pair([baseline, candidate])

    def test_matrix_has_all_prespecified_campaigns(self):
        tasks = experiments.matrix()
        self.assertEqual(len(tasks), 616)
        self.assertEqual(len({json.dumps(t, sort_keys=True) for t in tasks}), 616)
        self.assertEqual(sum(t["campaign"] == "ratio" for t in tasks), 360)
        self.assertEqual(sum(t["campaign"] == "workload" for t in tasks), 144)
        self.assertEqual(sum(t["campaign"] == "long_horizon" for t in tasks), 112)


if __name__ == "__main__":
    unittest.main()
