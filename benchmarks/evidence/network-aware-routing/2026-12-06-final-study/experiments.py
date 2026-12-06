# SPDX-License-Identifier: Apache-2.0
"""Frozen supplemental simulation matrix; no changes to either engine or scorer."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import random
import subprocess
import time

HERE = Path(__file__).resolve().parent
PRIMARY = HERE.parent / "2026-12-05-primary-grid"
spec = importlib.util.spec_from_file_location("primary_study", PRIMARY / "study.py")
primary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(primary)


def workload(p):
    n, seed = p["n"], p["seed"]
    lengths = {"short": [64] * n, "400": [400] * n, "long": [2000] * n,
               "mixed": [64] * (n // 2) + [2000] * (n - n // 2)}[p["output"]]
    rng, arrivals = random.Random(seed), random.Random(seed + 10000)
    rng.shuffle(lengths)
    prompts = [16384] * n
    if p["scenario"] == "prompt_mix":
        prompts = [4096] * (n // 2) + [32768] * (n - n // 2)
        random.Random(seed + 20000).shuffle(prompts)
    t, rows = 0.0, []
    for i, (output, tokens) in enumerate(zip(lengths, prompts)):
        t += arrivals.expovariate(p["rate"] / 1000)
        stamp = (t // 8000) * 8000 + (t % 8000) / 4 if p["scenario"] == "bursty" else t
        blocks = tokens // 512
        shared = {0: 0, 50: blocks // 2, 90: round(blocks * 29 / 32)}[p["sharing"]]
        family = rng.randrange(20)
        hashes = [family * 1000 + j for j in range(shared)]
        hashes += [100000 + i * 128 + j for j in range(blocks - shared)]
        rows.append(dict(timestamp=stamp, input_length=tokens, output_length=output, hash_ids=hashes))
    return rows


def matrix():
    capacity = json.loads((PRIMARY / "saturation.json").read_text())
    def rate(sharing, output, mode, load):
        b = next(b for b in capacity if (b["sharing"], b["output"], b["mode"]) == (sharing, output, mode))
        return b["stable_rate"] * load
    tasks = []
    def add(campaign, scenario, sharing, output, mode, load, seed, weight,
            pworkers=8, dworkers=4, n=1000, contention=True):
        reference_output = "mixed" if output == "long" else output
        tasks.append(dict(campaign=campaign, scenario=scenario, sharing=sharing, output=output,
                          mode=mode, load=load, rate=rate(sharing, reference_output, mode, load),
                          seed=seed, weight=weight, prefill=pworkers, decode=dworkers,
                          n=n, contention=contention))
    # Same total worker budget and identical offered traces; overloaded ratios stay in results.
    for sharing, output, load, seed, weight, ratio in itertools.product(
        (0, 90), ("short", "mixed"), (0.7, 0.9), range(601, 606), (0, 1, 4), ((8, 4), (6, 6), (4, 8))
    ):
        add("ratio", "poisson", sharing, output, "destination_missing", load, seed, weight, *ratio)
    for scenario, sharing, load, seed, weight in itertools.product(
        ("poisson", "bursty", "prompt_mix", "long"), (0, 90), (0.7, 0.9), range(601, 604), (0, 1, 4)
    ):
        add("workload", scenario, sharing, "long" if scenario == "long" else "mixed",
            "destination_missing", load, seed, weight)
    for (sharing, output), mode, seed, setting in itertools.product(
        ((0, "mixed"), (90, "short")), ("destination_missing", "full_prompt"), range(601, 608),
        ((0, True), (1, True), (4, True), (0, False))
    ):
        # Selected variable mixed case and high-sharing short case test horizon sensitivity.
        add("long_horizon", "poisson", sharing, output, mode, 0.9, seed, setting[0],
            n=4000, contention=setting[1])
    assert len(tasks) == 616
    return tasks


class Runner:
    def __init__(self):
        self.template = primary.prepare()
        self.env = primary.environment()
        self.binary = primary.DYNAMO / "target/release/examples/hpn_replay"
        self.identity = dict(binary_sha256=primary.digest(self.binary),
                             runner_sha256=primary.digest(Path(__file__)),
                             primary_runner_sha256=primary.digest(PRIMARY / "study.py"),
                             overlay_sha256=primary.digest(PRIMARY / "systems/a100_sxm.yaml"),
                             ais_source=self.env["HPN_AISIMULATE_SOURCE"],
                             dynamo_source=self.env["HPN_DYNAMO_SOURCE"])

    def run(self, p):
        key = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:20]
        folder = HERE / "cases" / key
        folder.mkdir(parents=True, exist_ok=True)
        rows = workload(p)
        trace_text = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
        config = json.loads(json.dumps(self.template))
        config.update(trace="trace.jsonl", out_dir="run", num_prefill_workers=p["prefill"],
                      num_decode_workers=p["decode"])
        config["engine"]["kv_transfer_timing_mode"] = p["mode"]
        if not p["contention"]:
            config["engine"].pop("kv_transfer_workers_per_nic")
        config["router"].update(transfer_load_weight=p["weight"],
                                transfer_decision_log=str(folder / "decisions.jsonl"))
        fingerprint = dict(**self.identity, trace_sha256=hashlib.sha256(trace_text.encode()).hexdigest(),
                           config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest())
        path = folder / "result.json"
        if path.exists():
            result = json.loads(path.read_text())
            if result["fingerprint"] != fingerprint:
                raise RuntimeError(f"Stale result: {path}")
            return result
        (folder / "trace.jsonl").write_text(trace_text)
        primary.save(folder / "experiment.json", config)
        started = time.perf_counter()
        with (folder / "runner.log").open("w") as log:
            subprocess.run([str(self.binary), str(folder / "experiment.json")], env=self.env,
                           cwd=primary.DYNAMO, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=300)
        records = [json.loads(s) for s in (folder / "run/requests.jsonl").read_text().splitlines()]
        if len(records) != p["n"] or len({r["uuid"] for r in records}) != p["n"] or any(
            r["terminal_status"] != "completed" or r["output_length"] != r["requested_output_length"]
            or r["ttft_ms"] is None for r in records
        ):
            raise RuntimeError(f"Incomplete replay: {folder}")
        result = dict(**p, fingerprint=fingerprint,
                      summary=json.loads((folder / "run/summary.json").read_text()),
                      timing=json.loads((folder / "run/timing.json").read_text()),
                      capacity=primary.capacity_metrics(records), wall_s=time.perf_counter() - started,
                      artifact_path=str(folder.relative_to(HERE)))
        primary.save(path, result)
        print(json.dumps(dict(**p, wall_s=round(result["wall_s"], 2),
                              ttft_p99=result["summary"]["ttft_ms"]["p99"])), flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    tasks = matrix()
    manifest = HERE / "experiment-matrix.json"
    if manifest.exists() and json.loads(manifest.read_text()) != tasks:
        raise RuntimeError("Frozen experiment matrix differs")
    primary.save(manifest, tasks)
    runner = Runner()
    if args.pilot:
        runner.run(tasks[0])
        return
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(runner.run, tasks))
    (HERE / "supplemental-results.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in results))


if __name__ == "__main__":
    main()
