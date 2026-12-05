# SPDX-License-Identifier: Apache-2.0
"""Summarize all paired grid outcomes without discarding regressions."""

import csv
import itertools
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent


def main():
    brackets = json.loads((HERE / "saturation.json").read_text())
    capacity_rows = []
    for path in sorted((HERE / "cases").glob("*/result.json")):
        row = json.loads(path.read_text())
        if row["phase"] == "capacity":
            capacity_rows.append(row)
    if capacity_rows:
        with (HERE / "capacity-results.jsonl").open("w") as file:
            for row in capacity_rows:
                file.write(json.dumps(row, sort_keys=True) + "\n")
    rows = [json.loads(s) for s in (HERE / "grid-results.jsonl").read_text().splitlines()]
    if len(rows) != 1296:
        raise ValueError(f"Expected 1296 completed grid runs, found {len(rows)}")
    index = {}
    for r in rows:
        key = tuple(r[k] for k in ("sharing", "output", "mode", "phase", "seed", "weight", "contention"))
        if key in index:
            raise ValueError(f"Duplicate run: {key}")
        index[key] = r
    paired = []
    for sharing, output, mode, load, weight in itertools.product(
        (0, 50, 90), ("short", "400", "mixed"), ("destination_missing", "full_prompt"),
        (0.3, 0.5, 0.7, 0.9), (0.25, 1, 4, 1000, "no_contention")
    ):
        values = []
        for seed in (501, 502, 503):
            base = index[sharing, output, mode, f"grid_{load}", seed, 0, True]
            reference = weight == "no_contention"
            candidate = index[sharing, output, mode, f"grid_{load}", seed, 0 if reference else weight, not reference]
            if base["fingerprint"]["trace_sha256"] != candidate["fingerprint"]["trace_sha256"]:
                raise ValueError("Unpaired trace")
            gains = {}
            for metric, quantile in (("ttft_ms", "p99"), ("transfer_ms", "p99"),
                                     ("itl_ms", "mean"), ("e2e_ms", "p99")):
                a, b = base["summary"][metric][quantile], candidate["summary"][metric][quantile]
                gains[f"{metric}_{quantile}_gain_pct"] = 100 * (a - b) / a if a else 0
            values.append(dict(seed=seed, **gains))
        column = "ttft_ms_p99_gain_pct"
        paired.append(dict(sharing=sharing, output=output, mode=mode, load=load, weight=weight,
                           median_gain_pct=statistics.median(v[column] for v in values),
                           min_gain_pct=min(v[column] for v in values),
                           max_gain_pct=max(v[column] for v in values),
                           positive_seeds=sum(v[column] > 0 for v in values), pairs=values))
    (HERE / "paired-results.json").write_text(json.dumps(paired, indent=2) + "\n")
    with (HERE / "paired-results.csv").open("w") as file:
        fields = [k for k in paired[0] if k != "pairs"]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(paired)
    lines = ["<!-- SPDX-License-Identifier: Apache-2.0 -->", "",
             "# Nominal A100 40 GB primary sensitivity study", "",
             "These are simulations using A100 **80 GB operation profiles**, a nominal 40 GiB "
             "capacity/bandwidth overlay, and a 25 GB/s logical full-duplex NIC per worker. "
             "They are not measured predictions for A100 40 GB or Slingshot.", "",
             "## Scope and method", "",
             "The complete grid contains **432 configurations × 3 paired seeds = 1,296 runs**, "
             "each with 1,000 requests: 3 prompt-sharing constructions × 3 output distributions "
             "× 2 transfer modes × 4 loads × 6 policy/reference settings. The six settings are "
             "contention with weights 0, 0.25, 1, 4, 1000, plus weight 0 with contention disabled. "
             "All use 8P4D, Qwen3-32B TP-4 workers, 16,384-token prompts, Poisson arrivals, "
             "and seeds 501–503. Sharing labels 0/50/90 mean 0/16/29 common blocks out of 32 "
             "within each of 20 prompt families; they are not achieved cache-hit rates. "
             "Output distributions are 64, 400, or an exact half 64 / half 2,000 tokens.", "",
             "Each workload and transfer mode has its own weight-zero contention capacity bracket. "
             "A run passes the finite-trace stability rule when completions divided by arrivals "
             "during the 25%–90% arrival interval are at least 0.95 and least-squares TTFT drift "
             "is at most 0.05 ms/ms. All three seeds must pass. An exponential search and "
             "bisection initially narrow the stable/unstable bracket to 10%; endpoints are then "
             "checked at 2,000 requests and expanded if required. The grid uses 30/50/70/90% "
             "of the lower endpoint. This operational rule and finite horizons do not prove "
             "asymptotic saturation. Longer runs or alternative tolerances may shift the knee.", "",
             "**TTFT SLO is undecided.** No SLO-constrained maximum rate or hardware accuracy "
             "is claimed. The no-contention rerun retains the fixed transfer delay and removes "
             "modeled NIC sharing; it is neither a zero-transfer oracle nor a bound on policies.", "",
             "Every replay is checked for exactly 1,000 completed requests with every requested "
             "output token. Traces, configs, per-request records, logs and timing provenance "
             "remain under ignored `cases/`; tracked JSONL retains summaries, capacity diagnostics, "
             "trace/config/binary/script hashes, resolved timing identities and artifact paths. "
             "Three seeds give ranges, not confidence intervals. Means and p99s are per run; "
             "reported gains are paired before computing their median. Runs begin with cold "
             "caches and reported metrics include startup and all 1,000 requests. The same "
             "seed set is used for the capacity search and grid; capacity normalization is "
             "exploratory rather than an independent held-out calibration.", "",
             "## Finite-trace capacity brackets", "",
             "| Sharing | Output | Transfer mode | Stable / unstable req/s |",
             "|---:|---|---|---:|"]
    for b in brackets:
        lines.append(f'| {b["sharing"]} | {b["output"]} | {b["mode"]} | '
                     f'{b["stable_rate"]:.3f} / {b["unstable_rate"]:.3f} |')
    lines += ["", "## All workloads at 90% of the lower capacity endpoint", "",
              "TTFT p99 gain in percent; positive means improvement versus weight zero on the "
              "same trace. Cells show median [minimum, maximum] across three seeds. This table "
              "includes every workload at this load; other loads and all weights are in "
              "`paired-results.csv` and the JSON file with per-seed metric gains.", "",
              "| Sharing | Output | Mode | Weight 1 | Weight 4 | No contention |",
              "|---:|---|---|---:|---:|---:|"]
    for sharing, output, mode in itertools.product((0, 50, 90), ("short", "400", "mixed"),
                                                  ("destination_missing", "full_prompt")):
        cells = []
        for w in (1, 4, "no_contention"):
            p = next(p for p in paired if (p["sharing"], p["output"], p["mode"], p["load"], p["weight"]) ==
                     (sharing, output, mode, 0.9, w))
            cells.append(f'{p["median_gain_pct"]:+.2f} [{p["min_gain_pct"]:+.2f}, {p["max_gain_pct"]:+.2f}]')
        lines.append(f'| {sharing} | {output} | {mode} | ' + " | ".join(cells) + " |")
    def selected(sharing, output, mode, weight):
        return next(p for p in paired if
                    (p["sharing"], p["output"], p["mode"], p["load"], p["weight"]) ==
                    (sharing, output, mode, 0.9, weight))

    short = selected(90, "short", "destination_missing", 1)
    full = selected(90, "short", "full_prompt", 1)
    free = selected(90, "short", "full_prompt", "no_contention")
    mixed = selected(0, "mixed", "destination_missing", 1)
    mixed4 = selected(0, "mixed", "destination_missing", 4)
    mixed_free = selected(0, "mixed", "destination_missing", "no_contention")
    lines += ["", "The benefit remains conditional. At 90% load with high-sharing short outputs, "
              f'weight 1 gives a destination-missing TTFT p99 gain of {short["median_gain_pct"]:+.2f}% '
              f'median ({short["min_gain_pct"]:+.2f} to {short["max_gain_pct"]:+.2f}% across seeds). '
              f'In full-prompt mode its median gain is {full["median_gain_pct"]:+.2f}%, while the '
              f'weight-zero no-contention rerun gives {free["median_gain_pct"]:+.2f}%. '
              f'With mixed outputs and no sharing, weight 1 gives {mixed["median_gain_pct"]:+.2f}% '
              f'median but ranges from {mixed["min_gain_pct"]:+.2f}% to {mixed["max_gain_pct"]:+.2f}%; '
              f'weight 4 gives {mixed4["median_gain_pct"]:+.2f}% median. '
              "These highlighted comparisons are selected from the complete table, not a universal "
              "policy ranking. The mixed no-sharing no-contention rerun itself gives "
              f'{mixed_free["median_gain_pct"]:+.2f}% median gain. Placement and downstream queueing '
              "change between runs; this reference is not a performance bound."]
    lines += ["", "## Hardware measurements and next qualification", "",
              "Hardware execution remains pending on the user's machine. `hardware_inventory.py` "
              "records runtime and topology before selecting separate prefill/decode FPM profiles. "
              "`transfer_probe.py` supplies paired-node, incast and duplex GPU transfer probes with "
              "TP-4 sharding and payload verification; its NCCL transport must be identified from "
              "the retained logs. It has not been GPU-tested here and does not establish NIXL "
              "performance or max-min fairness. See `HARDWARE.md` and `onboarding-checkpoint.json`.", ""]
    (HERE / "REPORT.md").write_text("\n".join(lines))
    print(f"Validated {len(rows)} completed runs and {len(paired)} paired conditions")


if __name__ == "__main__":
    main()
