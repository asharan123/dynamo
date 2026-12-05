# SPDX-License-Identifier: Apache-2.0
import json
import unittest

from study import capacity_metrics, trace
from transfer_probe import edges


class StudyChecks(unittest.TestCase):
    def test_transfer_topologies_preserve_tp_shards(self):
        self.assertEqual(edges("pair", 2), [(i, i + 4) for i in range(4)])
        self.assertEqual(len(edges("incast", 3)), 8)
        self.assertEqual(set(edges("duplex", 2)),
                         {(i, i + 4) for i in range(4)} | {(i + 4, i) for i in range(4)})
        with self.assertRaises(ValueError):
            edges("incast", 2)

    def test_workload_pairing_across_loads(self):
        slow = [json.loads(s) for s in trace(501, 50, "mixed", 1, 100).splitlines()]
        fast = [json.loads(s) for s in trace(501, 50, "mixed", 2, 100).splitlines()]
        self.assertEqual(sum(r["output_length"] == 64 for r in slow), 50)
        for a, b in zip(slow, fast):
            self.assertEqual(a["hash_ids"], b["hash_ids"])
            self.assertEqual(a["output_length"], b["output_length"])
            self.assertAlmostEqual(a["timestamp"], b["timestamp"] * 2)
        self.assertEqual(len(set(slow[0]["hash_ids"]) & set(slow[1]["hash_ids"])),
                         16 if slow[0]["hash_ids"][0] == slow[1]["hash_ids"][0] else 0)

    def test_capacity_distinguishes_draining_from_sustained_service(self):
        stable = [dict(arrival_time_ms=i * 1000, terminal_time_ms=i * 1000 + 100,
                       ttft_ms=50) for i in range(1000)]
        overloaded = [dict(arrival_time_ms=i * 1000, terminal_time_ms=i * 2000 + 100,
                           ttft_ms=i * 1000 + 50) for i in range(1000)]
        self.assertTrue(capacity_metrics(stable)["stable"])
        self.assertFalse(capacity_metrics(overloaded)["stable"])

    def test_ninety_percent_is_trace_sharing_not_achieved_hit_rate(self):
        rows = [json.loads(s) for s in trace(501, 90, "400", 1, 100).splitlines()]
        self.assertTrue(all(len(r["hash_ids"]) == 32 for r in rows))
        self.assertTrue(all(sum(h < 100000 for h in r["hash_ids"]) == 29 for r in rows))


if __name__ == "__main__":
    unittest.main()
