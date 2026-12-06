# SPDX-License-Identifier: Apache-2.0
"""Reduce complete replay evidence into paired metrics and publication figures."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as st

HERE = Path(__file__).resolve().parent
PRIMARY = HERE.parent / "2026-12-05-primary-grid"


def stats(values):
    values = sorted(values)
    return dict(mean=st.mean(values), p50=values[math.ceil(len(values) * .5) - 1],
                p99=values[math.ceil(len(values) * .99) - 1], max=values[-1])


def intervals_busy(intervals):
    total, end = 0.0, -math.inf
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def window_metrics(records):
    data = defaultdict(list)
    for r in records:
        for target, field in (("ttft", "ttft_ms"), ("itl", "itl_ms"), ("e2e", "e2e_latency_ms")):
            data[target].append(r[field])
        data["transfer"].append(r["destination_activated_ms"] - r["destination_reserved_ms"])
        data["reservation"].append(r["destination_reserved_ms"] - r["source_held_ms"])
        data["prefill_queue"].append(r["prefill_admit_ms"] - r["arrival_time_ms"])
    result = {key: stats(values) for key, values in data.items()}
    result["prefill_hit"] = sum(r["reused_input_tokens"] for r in records) / sum(r["input_length"] for r in records)
    result["destination_hit"] = 1 - sum(r["destination_missing_tokens"] for r in records) / sum(r["input_length"] for r in records)
    result["readmissions"] = sum(r["readmission_count"] for r in records)
    return result


def placement(records):
    ordered = sorted(records, key=lambda r: r["uuid"])
    return dict(ids_sha256=hashlib.sha256("\n".join(r["uuid"] for r in ordered).encode()).hexdigest(),
                workers=[r["decode_worker_idx"] for r in ordered])


def decisions(path):
    if not path.exists():
        return None
    sums = defaultdict(float)
    count = 0
    for line in path.open():
        d = json.loads(line)
        candidates = d["candidates"]
        chosen = next(c for c in candidates if c["rank"] == d["selected_rank"])
        mem_min = min(c["decode_blocks"] for c in candidates)
        network = lambda c: c["transfer_blocks"] * max(d["sending"], c["receiving"])
        mem_best_network = min(network(c) for c in candidates if c["decode_blocks"] == mem_min)
        net_min = min(map(network, candidates))
        receiver_pressure = any(c["receiving"] > d["sending"] for c in candidates)
        sums["sender_dominates_all"] += d["sending"] > 0 and not receiver_pressure
        sums["receiver_pressure"] += receiver_pressure
        sums["memory_network_conflict"] += receiver_pressure and mem_best_network > net_min
        sums["chosen_not_memory_min"] += chosen["decode_blocks"] > mem_min
        sums["chosen_busy_rx"] += chosen["receiving"] > 0
        sums["memory_spread_blocks"] += max(c["decode_blocks"] for c in candidates) - mem_min
        sums["memory_cv"] += st.pstdev(c["decode_blocks"] for c in candidates) / max(1, st.mean(c["decode_blocks"] for c in candidates))
        count += 1
    return dict(decisions=count, **{key: value / count for key, value in sums.items()}) if count else None


def reduce_run(row, base):
    folder = base / row["artifact_path"]
    path = folder / "run/requests.jsonl"
    raw = path.read_bytes()
    records = [json.loads(line) for line in raw.splitlines()]
    n = row["n"]
    if len(records) != n or any(r["terminal_status"] != "completed" or r["output_length"] != r["requested_output_length"] for r in records):
        raise ValueError(f"Incomplete raw replay: {path}")
    records.sort(key=lambda r: r["arrival_time_ms"])
    windows = {"all": records, "post25": records[n // 4:], "first25": records[:n // 4]}
    metrics = {name: window_metrics(part) for name, part in windows.items()}
    tx, rx = defaultdict(list), defaultdict(list)
    for r in records:
        start, stop = r["destination_reserved_ms"], r["destination_activated_ms"]
        if stop > start:
            tx[r["prefill_worker_idx"]].append((start, stop))
            rx[r["decode_worker_idx"]].append((start, stop))
    horizon = max(r["terminal_time_ms"] for r in records) - records[0]["arrival_time_ms"]
    p, d = row.get("prefill", 8), row.get("decode", 4)
    metrics["transfer_interval_occupancy"] = dict(
        tx_busy_fraction=sum(intervals_busy(v) for v in tx.values()) / p / horizon,
        rx_busy_fraction=sum(intervals_busy(v) for v in rx.values()) / d / horizon,
        observation_ms=horizon)
    metrics["routing"] = decisions(folder / "decisions.jsonl")
    metadata = {k: v for k, v in row.items() if k not in ("summary", "timing")}
    return dict(**metadata, metrics=metrics, placement=placement(records),
                raw_sha256=hashlib.sha256(raw).hexdigest())


def load_primary():
    rows = [json.loads(s) for s in (PRIMARY / "grid-results.jsonl").read_text().splitlines()]
    for r in rows:
        r["load"] = float(r["phase"].split("_")[1])
        r.update(campaign="primary", scenario="poisson", prefill=8, decode=4)
    return rows


def pair(rows):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("campaign", "scenario", "sharing", "output", "mode", "load", "rate", "seed", "prefill", "decode", "n"))
        groups[key].append(row)
    pairs = []
    for group in groups.values():
        bases = [r for r in group if r["weight"] == 0 and r["contention"]]
        if len(bases) != 1:
            raise ValueError("Each condition needs exactly one weight-zero contention baseline")
        baseline = bases[0]
        for r in group:
            if r is baseline:
                continue
            if r["fingerprint"]["trace_sha256"] != baseline["fingerprint"]["trace_sha256"]:
                raise ValueError("Unpaired input traces")
            item = {k: r[k] for k in ("campaign", "scenario", "sharing", "output", "mode", "load", "rate", "seed", "prefill", "decode", "n", "weight", "contention")}
            item["gains"] = {}
            for window in ("all", "post25", "first25"):
                out = {}
                for metric in ("ttft", "itl", "e2e", "transfer", "reservation", "prefill_queue"):
                    for quantile in ("mean", "p99"):
                        a = baseline["metrics"][window][metric][quantile]
                        b = r["metrics"][window][metric][quantile]
                        out[f"{metric}_{quantile}"] = 100 * (a - b) / a if a else None
                item["gains"][window] = out
            item["baseline_ttft_p99_ms"] = baseline["metrics"]["all"]["ttft"]["p99"]
            item["candidate_ttft_p99_ms"] = r["metrics"]["all"]["ttft"]["p99"]
            item["baseline_post25_ttft_p99_ms"] = baseline["metrics"]["post25"]["ttft"]["p99"]
            item["candidate_post25_ttft_p99_ms"] = r["metrics"]["post25"]["ttft"]["p99"]
            item["baseline_readmissions"] = baseline["metrics"]["all"]["readmissions"]
            item["candidate_readmissions"] = r["metrics"]["all"]["readmissions"]
            item["baseline_capacity"] = baseline["capacity"]
            item["baseline_routing"] = baseline["metrics"]["routing"]
            item["candidate_routing"] = r["metrics"]["routing"]
            if baseline["placement"]["ids_sha256"] != r["placement"]["ids_sha256"]:
                raise ValueError("Placement IDs differ")
            item["changed_decode_worker_fraction"] = st.mean(
                a != b for a, b in zip(baseline["placement"]["workers"], r["placement"]["workers"]))
            pairs.append(item)
    return pairs


def aggregate(pairs):
    grouped = defaultdict(list)
    keys = ("campaign", "scenario", "sharing", "output", "mode", "load", "rate", "prefill", "decode", "n", "weight", "contention")
    for p in pairs:
        grouped[tuple(p[k] for k in keys)].append(p)
    result = []
    for key, group in grouped.items():
        item = dict(zip(keys, key))
        item["seeds"] = [p["seed"] for p in group]
        for window in ("all", "post25"):
            for metric in ("ttft_p99", "transfer_p99", "itl_mean", "e2e_p99", "reservation_p99"):
                values = [p["gains"][window][metric] for p in group if p["gains"][window][metric] is not None]
                if values:
                    item[f"{window}_{metric}"] = dict(median=st.median(values), minimum=min(values), maximum=max(values),
                                                     positive=sum(v > 0 for v in values), samples=len(values))
        item["baseline_stable_seeds"] = sum(p["baseline_capacity"]["stable"] for p in group)
        for field in ("baseline_ttft_p99_ms", "candidate_ttft_p99_ms", "baseline_post25_ttft_p99_ms", "candidate_post25_ttft_p99_ms", "baseline_readmissions", "candidate_readmissions", "changed_decode_worker_fraction"):
            item[field] = st.median(p[field] for p in group)
        for field in ("baseline_routing", "candidate_routing"):
            available = [p[field] for p in group if p[field]]
            item[field] = {k: st.mean(p[k] for p in available) for k in available[0]} if available else None
        result.append(item)
    return result


def figures(aggregated):
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    primary = [r for r in aggregated if r["campaign"] == "primary" and r["contention"] and r["weight"] == 1]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
    for col, output in enumerate(("short", "400", "mixed")):
        for row, mode in enumerate(("destination_missing", "full_prompt")):
            ax = axes[row, col]
            for sharing, color in ((0, "#244b74"), (50, "#c27220"), (90, "#287c68")):
                points = sorted((r for r in primary if (r["output"], r["mode"], r["sharing"]) == (output, mode, sharing)), key=lambda r: r["load"])
                xs = [r["load"] * 100 for r in points]
                ys = [r["all_ttft_p99"]["median"] for r in points]
                ax.plot(xs, ys, "o-", color=color, label=f"{sharing}% shared blocks")
                ax.fill_between(xs, [r["all_ttft_p99"]["minimum"] for r in points], [r["all_ttft_p99"]["maximum"] for r in points], color=color, alpha=.12)
            ax.axhline(0, color="black", lw=.6)
            ax.set_title(f"{output}; {mode.replace('_', ' ')}", fontsize=10)
            ax.grid(alpha=.2)
            if row == 1: ax.set_xlabel("% of finite-trace lower capacity endpoint")
            if col == 0: ax.set_ylabel("TTFT p99 gain (%)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Primary grid, weight 1: median and seed range (three seeds)")
    fig.tight_layout()
    fig.savefig(HERE / "primary-load-curves.pdf")
    fig.savefig(HERE / "primary-load-curves.png", dpi=170)
    plt.close(fig)
    ratio = [r for r in aggregated if r["campaign"] == "ratio" and r["weight"] == 1 and r["load"] == .9]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for sharing, output, color in ((0, "short", "#244b74"), (0, "mixed", "#c27220"), (90, "short", "#287c68"), (90, "mixed", "#814a82")):
        points = sorted((r for r in ratio if (r["sharing"], r["output"]) == (sharing, output)), key=lambda r: -r["prefill"])
        x = list(range(len(points)))
        label = f"sharing {sharing}, {output}"
        axes[0].plot(x, [r["all_ttft_p99"]["median"] for r in points], "o-", color=color, label=label)
        axes[1].plot(x, [100 * r["baseline_routing"]["sender_dominates_all"] for r in points], "o-", color=color)
    for ax in axes:
        ax.set_xticks([0, 1, 2], ["8P4D", "6P6D", "4P8D"])
        ax.grid(alpha=.2)
    axes[0].axhline(0, color="black", lw=.6)
    axes[0].set_ylabel("Median TTFT p99 gain (%)")
    axes[0].legend(fontsize=7)
    axes[1].set_ylabel("Baseline source-count-dominated decisions (%)")
    fig.suptitle("P:D sensitivity: matched offered traces, five independent seeds")
    fig.tight_layout()
    fig.savefig(HERE / "ratio-and-source-pressure.pdf")
    fig.savefig(HERE / "ratio-and-source-pressure.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--reuse-primary", action="store_true")
    parser.add_argument("--from-metrics", action="store_true", help="Reanalyze tracked reductions without raw cases")
    args = parser.parse_args()
    reduced = []
    if args.from_metrics:
        reduced = [json.loads(line) for line in (HERE / "all-metrics.jsonl").read_text().splitlines()]
    elif args.reuse_primary:
        reduced = [json.loads(line) for line in (HERE / "primary-metrics.jsonl").read_text().splitlines()]
        originals = load_primary()
        if len(reduced) != len(originals) or any(a["fingerprint"] != b["fingerprint"] for a, b in zip(reduced, originals)):
            raise ValueError("Primary cache differs from frozen evidence")
        for row in reduced:
            if "placement" not in row:
                records = [json.loads(s) for s in (PRIMARY / row["artifact_path"] / "run/requests.jsonl").read_text().splitlines()]
                row["placement"] = placement(records)
    else:
        for i, row in enumerate(load_primary()):
            reduced.append(reduce_run(row, PRIMARY))
            if i % 100 == 0: print("primary reduced", i, flush=True)
    if not args.from_metrics:
        (HERE / "primary-metrics.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in reduced))
    if args.primary_only:
        return
    if not args.from_metrics:
        for i, row in enumerate(map(json.loads, (HERE / "supplemental-results.jsonl").read_text().splitlines())):
            reduced.append(reduce_run(row, HERE))
            if i % 100 == 0: print("supplemental reduced", i, flush=True)
    (HERE / "all-metrics.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in reduced))
    pairs = pair(reduced)
    (HERE / "paired-metrics.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in pairs))
    aggregated = aggregate(pairs)
    (HERE / "aggregated-metrics.json").write_text(json.dumps(aggregated, indent=2, sort_keys=True) + "\n")
    with (HERE / "paired-metrics.csv").open("w", newline="") as f:
        fields = [k for k in pairs[0] if k not in ("gains", "baseline_capacity", "baseline_routing", "candidate_routing")]
        gain_fields = [f"{window}_{metric}" for window in ("all", "post25", "first25") for metric in pairs[0]["gains"][window]]
        writer = csv.DictWriter(f, fieldnames=fields + gain_fields, lineterminator="\n")
        writer.writeheader()
        for p in pairs:
            flat = {k: p[k] for k in fields}
            flat.update({f"{window}_{k}": v for window, values in p["gains"].items() for k, v in values.items()})
            writer.writerow(flat)
    figures(aggregated)
    print("Reduced", len(reduced), "runs into", len(pairs), "paired comparisons", flush=True)


if __name__ == "__main__":
    main()
