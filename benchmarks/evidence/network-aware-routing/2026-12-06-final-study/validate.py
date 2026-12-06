# SPDX-License-Identifier: Apache-2.0
"""Validate the frozen compact evidence, counts, pairing and resolved timing identities."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import uuid

import experiments

HERE = Path(__file__).resolve().parent
PRIMARY = HERE.parent / "2026-12-05-primary-grid"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    metrics = [json.loads(s) for s in (HERE / "all-metrics.jsonl").read_text().splitlines()]
    primary = [json.loads(s) for s in (PRIMARY / "grid-results.jsonl").read_text().splitlines()]
    extended = [json.loads(s) for s in (HERE / "supplemental-results.jsonl").read_text().splitlines()]
    pairs = [json.loads(s) for s in (HERE / "paired-metrics.jsonl").read_text().splitlines()]
    assert len(metrics) == 1912 and len(primary) == 1296 and len(extended) == 616
    assert len(pairs) == 1500
    assert sum(r["n"] for r in metrics) == 2248000
    expected = experiments.matrix()
    keys = tuple(expected[0])
    actual = [{k: r[k] for k in keys} for r in extended]
    assert Counter(json.dumps(r, sort_keys=True) for r in actual) == Counter(json.dumps(r, sort_keys=True) for r in expected)
    assert json.loads((HERE / "experiment-matrix.json").read_text()) == expected
    expected_ids = {n: hashlib.sha256("\n".join(str(uuid.UUID(int=i)) for i in range(1, n + 1)).encode()).hexdigest()
                    for n in (1000, 4000)}
    for r in metrics:
        assert r["placement"]["ids_sha256"] == expected_ids[r["n"]]
        assert len(r["placement"]["workers"]) == r["n"]
        assert all(0 <= worker < r["decode"] for worker in r["placement"]["workers"])
        assert len(r["raw_sha256"]) == 64
        for fraction in ("tx_busy_fraction", "rx_busy_fraction"):
            assert 0 <= r["metrics"]["transfer_interval_occupancy"][fraction] <= 1
    for r in primary + extended:
        assert r["summary"]["requests"] == r["n"]
        for role in ("prefill", "decode"):
            config = r["timing"][role]["config"]
            resolved = r["timing"][role]["provenance"]["config"]
            assert config["model"] == "Qwen/Qwen3-32B" and config["tp"] == 4
            assert config["estimation_mode"] == "op_level" and config["fallback_policy"] == "deny"
            assert config["worker_type"] == role
            assert resolved["backend_version"] == "0.14.0"
        assert r["timing"]["sources"]["aisimulate"] == r["fingerprint"]["ais_source"]
        assert r["timing"]["sources"]["dynamo"] == r["fingerprint"]["dynamo_source"]
    assert len({r["fingerprint"]["binary_sha256"] for r in primary + extended}) == 1
    assert all(r["fingerprint"]["runner_sha256"] == sha(HERE / "experiments.py") for r in extended)
    assert all(r["fingerprint"]["primary_runner_sha256"] == sha(PRIMARY / "study.py") for r in extended)
    # Every case has one baseline; pairing was checked against exact trace SHA-256 in analyze.py.
    assert Counter(r["campaign"] for r in metrics) == Counter(primary=1296, ratio=360, workload=144, long_horizon=112)
    result = dict(status="passed", evaluation_runs=1912, evaluation_requests=2248000,
                  paired_comparisons=1500, primary_runs=1296, supplemental_runs=616,
                  timing="Live canonical op_level/deny, TP4, resolved vLLM 0.14.0 for both roles",
                  lifecycle="Request/token completion checked against raw records during execution/reduction; compact IDs verified unique",
                  hardware_accuracy="unvalidated; no target GPU or Slingshot measurements",
                  ttft_slo="not selected; no SLO-compliant capacity claim",
                  raw_records="Retained locally in ignored cases directories; hashes are in all-metrics.jsonl",
                  hashes={p.name: sha(p) for p in sorted(HERE.iterdir()) if p.is_file()
                          and p.name not in ("validation.json", "primary-metrics.jsonl", "primary-aggregated.json", "pilot-matrix.json")
                          and p.suffix not in (".log",)})
    (HERE / "validation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "hashes"}, indent=2))


if __name__ == "__main__":
    main()
