# SPDX-License-Identifier: Apache-2.0
"""Finite-trace capacity brackets and a paired, nominal-hardware sensitivity grid."""

import argparse
import concurrent.futures
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import time

HERE = Path(__file__).resolve().parent
DYNAMO = HERE.parents[3]
AIS = DYNAMO.parent
MODES = ("destination_missing", "full_prompt")
OUTPUTS = ("short", "400", "mixed")
SEEDS = (501, 502, 503)


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    systems = HERE / "systems"
    systems.mkdir(exist_ok=True)
    original = AIS / "python/aisimulate/src/aisimulate_core/systems"
    overlay = HERE.parent / "2026-11-06-nominal-a100-40/a100_sxm_nominal_40gb.yaml"
    (systems / "a100_sxm.yaml").write_text(
        overlay.read_text().replace("data_dir: data/a100_sxm", f"data_dir: {original}/data/a100_sxm")
    )
    for source in original.iterdir():
        target = systems / source.name
        if not target.exists():
            target.symlink_to(source, target_is_directory=source.is_dir())
    template = json.loads((DYNAMO / "lib/mocker/examples/hpn_calibration/template.json").read_text())
    template["engine"]["timing_model"]["config"]["systems_paths"] = [str(systems)]
    return template


def environment():
    python = AIS / ".hpn-venv/bin/python"
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    env["PYTHONPATH"] = subprocess.check_output(
        [str(python), "-E", "-c", "import sys; print(':'.join(p for p in sys.path[1:] if p))"], text=True
    ).strip()
    for repo, key in ((AIS, "AISIMULATE"), (DYNAMO, "DYNAMO")):
        rev = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        env[f"HPN_{key}_SOURCE"] = rev
    return env


def trace(seed, sharing, output, rate, n):
    # Separate streams keep prompts, output lengths and interarrival quantiles paired across rates.
    rng = random.Random(seed)
    arrivals = random.Random(seed + 10000)
    lengths = {"short": [64] * n, "400": [400] * n,
               "mixed": [64] * (n // 2) + [2000] * (n - n // 2)}[output]
    rng.shuffle(lengths)
    shared = {0: 0, 50: 16, 90: 29}[sharing]
    now = 0.0
    rows = []
    for i, length in enumerate(lengths):
        now += arrivals.expovariate(rate / 1000)
        family = rng.randrange(20)
        hashes = [family * 100 + j for j in range(shared)]
        hashes += [100000 + i * 32 + j for j in range(32 - shared)]
        rows.append(json.dumps(dict(timestamp=now, input_length=16384,
                                    output_length=length, hash_ids=hashes), separators=(",", ":")))
    return "\n".join(rows) + "\n"


def capacity_metrics(records):
    ordered = sorted(records, key=lambda r: r["arrival_time_ms"])
    middle = ordered[len(ordered) // 4:len(ordered) * 9 // 10]
    lo, hi = middle[0]["arrival_time_ms"], middle[-1]["arrival_time_ms"]
    offered = sum(lo <= r["arrival_time_ms"] <= hi for r in ordered)
    completed = sum(lo <= r["terminal_time_ms"] <= hi for r in ordered)
    xs = [r["arrival_time_ms"] for r in middle]
    ys = [r["ttft_ms"] for r in middle]
    xm, ym = statistics.mean(xs), statistics.mean(ys)
    slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / sum((x - xm) ** 2 for x in xs)
    return dict(completion_to_arrival_ratio=completed / offered, ttft_drift_ms_per_ms=slope,
                stable=completed / offered >= 0.95 and slope <= 0.05,
                interval_ms=[lo, hi])


class Study:
    def __init__(self, args):
        self.args = args
        self.template = prepare()
        self.env = environment()
        self.binary = DYNAMO / "target/release/examples/hpn_replay"
        self.identity = dict(binary_sha256=digest(self.binary), script_sha256=digest(Path(__file__)),
                             overlay_sha256=digest(HERE / "systems/a100_sxm.yaml"),
                             ais_source=self.env["HPN_AISIMULATE_SOURCE"],
                             dynamo_source=self.env["HPN_DYNAMO_SOURCE"])

    def run(self, phase, sharing, output, mode, rate, seed, weight=0, contention=True, n=None):
        n = n or self.args.requests
        parameters = dict(phase=phase, sharing=sharing, output=output, mode=mode,
                          rate=rate, seed=seed, weight=weight, contention=contention, n=n)
        key = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()[:20]
        folder = HERE / "cases" / key
        folder.mkdir(parents=True, exist_ok=True)
        trace_text = trace(seed, sharing, output, rate, n)
        config = json.loads(json.dumps(self.template))
        config.update(trace="trace.jsonl", out_dir="run")
        config["engine"]["kv_transfer_timing_mode"] = mode
        if not contention:
            config["engine"].pop("kv_transfer_workers_per_nic")
        config["router"]["transfer_load_weight"] = weight
        fingerprint = dict(**self.identity, trace_sha256=hashlib.sha256(trace_text.encode()).hexdigest(),
                           config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest())
        result = folder / "result.json"
        if result.exists():
            row = json.loads(result.read_text())
            if row["fingerprint"] != fingerprint:
                raise RuntimeError(f"Stale evidence: {result}; use a new study directory")
            return row
        (folder / "trace.jsonl").write_text(trace_text)
        save(folder / "experiment.json", config)
        started = time.perf_counter()
        with (folder / "runner.log").open("w") as log:
            subprocess.run([str(self.binary), str(folder / "experiment.json")], env=self.env,
                           cwd=DYNAMO, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
        records = [json.loads(line) for line in (folder / "run/requests.jsonl").read_text().splitlines()]
        if len(records) != n or any(r["terminal_status"] != "completed" or
                                    r["output_length"] != r["requested_output_length"] or
                                    r["ttft_ms"] is None for r in records):
            raise RuntimeError(f"Incomplete replay: {folder}")
        row = dict(**parameters, fingerprint=fingerprint,
                   summary=json.loads((folder / "run/summary.json").read_text()),
                   timing=json.loads((folder / "run/timing.json").read_text()),
                   capacity=capacity_metrics(records), wall_s=time.perf_counter() - started,
                   artifact_path=str(folder.relative_to(HERE)))
        save(result, row)
        print(json.dumps(dict(**parameters, wall_s=round(row["wall_s"], 2),
                              p99_ms=round(row["summary"]["ttft_ms"]["p99"], 2),
                              **row["capacity"])), flush=True)
        return row

    def batch(self, tasks):
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.args.jobs) as pool:
            return list(pool.map(lambda task: self.run(**task), tasks))

    def saturation(self):
        path = HERE / "saturation.json"
        brackets = json.loads(path.read_text()) if path.exists() else []
        for sharing, output, mode in itertools.product((0, 50, 90), OUTPUTS, MODES):
            workload = dict(sharing=sharing, output=output, mode=mode)
            if any(all(b[k] == v for k, v in workload.items()) for b in brackets):
                continue

            def stable(rate, n=None):
                rows = self.batch([dict(phase="capacity", **workload, rate=rate, seed=s, n=n) for s in SEEDS])
                return all(r["capacity"]["stable"] for r in rows)

            low, high = 0.0, 1.0
            while stable(high):
                low, high = high, high * 2
                if high > 128:
                    raise RuntimeError(f"No overloaded rate found: {workload}")
            if low == 0:
                low = high / 2
                while not stable(low):
                    high, low = low, low / 2
                    if low < 0.001:
                        raise RuntimeError(f"No stable rate found: {workload}")
            while high / low > 1.10:
                mid = (low + high) / 2
                if stable(mid):
                    low = mid
                else:
                    high = mid
            # A longer horizon must preserve the bracket before it normalizes a grid.
            low_ok = stable(low, self.args.requests * 2)
            high_ok = stable(high, self.args.requests * 2)
            for _ in range(12):
                if low_ok and not high_ok:
                    break
                if not low_ok:
                    low *= 0.9
                    low_ok = stable(low, self.args.requests * 2)
                if high_ok:
                    high *= 1.1
                    high_ok = stable(high, self.args.requests * 2)
            bracket = dict(**workload, stable_rate=low, unstable_rate=high,
                           double_horizon_confirmed=low_ok and not high_ok,
                           requests=self.args.requests, seeds=SEEDS, fingerprint=self.identity)
            brackets.append(bracket)
            save(path, brackets)
            if not bracket["double_horizon_confirmed"]:
                print(f"UNCONFIRMED capacity bracket: {workload}", flush=True)

    def grid(self):
        brackets = json.loads((HERE / "saturation.json").read_text())
        if len(brackets) != 18 or any(not b["double_horizon_confirmed"] or b["fingerprint"] != self.identity for b in brackets):
            raise RuntimeError("All 18 capacity brackets must be current and double-horizon confirmed")
        tasks = []
        for b, load, seed in itertools.product(brackets, (0.3, 0.5, 0.7, 0.9), SEEDS):
            workload = {k: b[k] for k in ("sharing", "output", "mode")}
            for weight, contention in ((0, True), (0.25, True), (1, True), (4, True), (1000, True), (0, False)):
                tasks.append(dict(phase=f"grid_{load}", **workload, rate=b["stable_rate"] * load,
                                  seed=seed, weight=weight, contention=contention))
        rows = self.batch(tasks)
        with (HERE / "grid-results.jsonl").open("w") as file:
            for row in rows:
                file.write(json.dumps(row, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "saturation", "grid", "all"))
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.requests < 100 or args.jobs < 1:
        parser.error("At least 100 requests and one job are required")
    study = Study(args)
    if args.phase == "pilot":
        study.run("pilot", 0, "short", MODES[0], 1.0, SEEDS[0])
    if args.phase in ("saturation", "all"):
        study.saturation()
    if args.phase in ("grid", "all"):
        study.grid()


if __name__ == "__main__":
    main()
