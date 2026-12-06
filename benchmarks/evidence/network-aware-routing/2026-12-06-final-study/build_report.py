# SPDX-License-Identifier: Apache-2.0
"""Generate a self-contained HTML report and standard LaTeX source from evidence."""

import html
import json
from pathlib import Path
import re
import statistics as st

HERE = Path(__file__).resolve().parent
TITLE = "When Does KV-Transfer Congestion Matter for Decode Routing?"
SUBTITLE = "A simulation sensitivity study"
AUTHORS = "Ambika Sharan, Wei-Sheng (Jason) Lin, Bailey Faulk"
REFERENCES = [
    ("Zhong et al. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving (2024).", "https://arxiv.org/abs/2401.09670"),
    ("Patel et al. Splitwise: Efficient generative LLM inference using phase splitting (2023).", "https://arxiv.org/abs/2311.18677"),
    ("Qin et al. Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving (2024).", "https://arxiv.org/abs/2407.00079"),
    ("Agrawal et al. Vidur: A Large-Scale Simulation Framework For LLM Inference (2024).", "https://arxiv.org/abs/2405.05465"),
    ("Dynamo replay placement and decision logging, pinned project source.", "https://github.com/asharan123/dynamo/blob/37402e3f1c/lib/mocker/src/replay/offline/extensions/kv_router/mod.rs"),
    ("AISimulate replay source, corrected scheduler revision edcbc713.", "https://github.com/jason34105533/aisimulate/tree/edcbc713ed65bf1c66a2fb3969523ee3cf77fc1a/crates/core/src/replay"),
    ("Primary 432-configuration study: matrix, capacity brackets and paired evidence.", "https://github.com/asharan123/dynamo/tree/37402e3f1c/benchmarks/evidence/network-aware-routing/2026-12-05-primary-grid"),
    ("Earlier 378-case corrected-scheduler rerun and bandwidth sensitivities.", "https://github.com/asharan123/dynamo/tree/f69f2bbf3705a49d53b04a3512bc28f44c92bd1a/benchmarks/evidence/network-aware-routing/2026-11-06-nominal-a100-40/edcbc713-rerun"),
    ("Live timing harness and documented A100 profile limitations.", "https://github.com/asharan123/dynamo/blob/37402e3f1c/lib/mocker/examples/hpn_calibration/README.md"),
    ("Packaged Qwen3-32B model configuration used to derive KV geometry.", "https://github.com/jason34105533/aisimulate/blob/edcbc713ed65bf1c66a2fb3969523ee3cf77fc1a/python/aisimulate/src/aisimulate_core/model_configs/Qwen--Qwen3-32B_config.json"),
    ("Ojewale. NetKV: Network-Aware Decode Instance Selection for Disaggregated LLM Inference (2026), arXiv v1.", "https://arxiv.org/abs/2606.03910v1"),
]


def cell(r, metric="all_ttft_p99"):
    v = r[metric]
    return f'{v["median"]:+.2f} [{v["minimum"]:+.2f}, {v["maximum"]:+.2f}]'


def document():
    data = json.loads((HERE / "aggregated-metrics.json").read_text())
    runs = [json.loads(s) for s in (HERE / "all-metrics.jsonl").read_text().splitlines()]
    def find(campaign="primary", **terms):
        result = [r for r in data if r["campaign"] == campaign and all(r[k] == v for k, v in terms.items())]
        if len(result) != 1:
            raise ValueError(f"Expected one condition: {campaign}, {terms}, got {len(result)}")
        return result[0]
    base_terms = dict(scenario="poisson", prefill=8, decode=4, contention=True)
    short = find(**base_terms, sharing=90, output="short", mode="destination_missing", load=.9, weight=1)
    mixed = find(**base_terms, sharing=0, output="mixed", mode="destination_missing", load=.9, weight=1)
    long_short = find("long_horizon", **base_terms, sharing=90, output="short", mode="destination_missing", load=.9, weight=1)
    long_mixed = find("long_horizon", **base_terms, sharing=0, output="mixed", mode="destination_missing", load=.9, weight=1)
    weight1000 = [r for r in data if r["campaign"] == "primary" and r["weight"] == 1000 and r["contention"]]
    itl_worse = sum(r["all_itl_mean"]["median"] < 0 for r in weight1000)
    # Explicit descriptive tests of the original qualitative hypotheses; no significance claims.
    curves = {}
    for r in data:
        if r["campaign"] == "primary" and r["contention"]:
            curves.setdefault((r["sharing"], r["output"], r["mode"], r["weight"]), {})[r["load"]] = r["all_ttft_p99"]["median"]
    interior_peaks = sum(max(v[.5], v[.7]) > max(v[.3], v[.9]) for v in curves.values())
    mixed_wins, comparisons = 0, 0
    for sharing in (0, 50, 90):
        for mode in ("destination_missing", "full_prompt"):
            for load in (.3, .5, .7, .9):
                for weight in (.25, 1, 4, 1000):
                    points = {output: find(**base_terms, sharing=sharing, output=output, mode=mode,
                                           load=load, weight=weight)["all_ttft_p99"]["median"]
                              for output in ("short", "400", "mixed")}
                    mixed_wins += points["mixed"] > max(points["short"], points["400"])
                    comparisons += 1
    sections = []
    def section(title, paragraphs, table=None, figure=None, formula=None):
        sections.append(dict(title=title, paragraphs=paragraphs, table=table, figure=figure, formula=formula))
    abstract = (
        "Decode routing based on active KV blocks can disagree with current network pressure: "
        "cached requests can occupy memory after their transfers end, while newly arriving state "
        "can congest a lightly occupied receiver. We study whether per-NIC transfer counts add "
        "useful information to Dynamo's memory signal. We implement an event-driven, full-duplex "
        "max-min NIC model and a block-scaled network term, then evaluate 1,296 primary simulations "
        "and 616 selected supplemental simulations. The effect is conditional. At 90% of a finite-trace "
        f'capacity reference, weight 1 gives {cell(short)}% TTFT p99 gain for high-sharing short outputs, '
        f'but {cell(mixed)}% for mixed outputs without sharing. '
        "Ranges are across three paired seeds. In selected seven-seed longer traces, the corresponding "
        f'medians are {long_short["all_ttft_p99"]["median"]:+.2f}% and '
        f'{long_mixed["all_ttft_p99"]["median"]:+.2f}%, respectively. '
        "Workload and worker-ratio sensitivities further qualify the finding. All results "
        "are a simulation sensitivity study using A100 80 GB operation profiles with nominal 40 GB "
        "capacity; no accuracy claim for A100 40 GB, Slingshot or ASPIRE 2A is made."
    )
    section("1. Question and context", [
        "Prefill processes a prompt and creates the key-value (KV) cache; decode repeatedly reads "
        "and extends that state. DistServe separates the phases and jointly plans their resources, "
        "while Splitwise exploits their different hardware demands [1, 2]. Disaggregation introduces "
        "a state transfer whose delay may depend on other transfers sharing the sender or receiver. "
        "Mooncake also organizes serving around distributed KV state [3]. These works establish the "
        "importance of state movement; we ask a narrower placement question about instantaneous NIC contention.",
        "The baseline in our pinned Dynamo replay pair chooses decode workers using active KV block "
        "load, with zero active-request weight and no decode cache-overlap credit [5]. Booked transfers "
        "already contribute to that memory signal. Memory therefore contains some network information, "
        "but a long-lived decode allocation can keep blocks occupied after its transfer finishes. "
        "We ask when exact transfer counts add information beyond those active blocks.",
        "Our contributions are the shared-NIC replay model, the count-based decode score and its "
        "instrumentation, a completed paired primary grid, and independent-seed sensitivity checks. "
        "This is a mechanism study, not an optimization claim about a measured production deployment. "
        "Simulation frameworks such as Vidur make CPU exploration useful [4], but their validation "
        "does not validate the different hardware assumptions used here.",
        "The closest routing comparison is NetKV [11], which supplies topology, self-contention "
        "and congestion through a network cost oracle and evaluates a 64-GPU four-tier fat-tree. "
        "Its ablation primarily credits static placement tiers. We instead use equal-capacity "
        "endpoint links on a flat fabric to isolate per-NIC counts. We do not claim the first "
        "network-aware decode policy or directly compare performance with NetKV's different setup."
    ])
    section("2. Model and routing policy", [
        "Each worker has one logical NIC with separate send and receive budgets of 25 decimal GB/s. "
        "A transfer uses its sender's transmit side and receiver's receive side. Progressive filling "
        "allocates max-min rates under those endpoint constraints. On a start, completion or cancellation, "
        "the model advances affected byte counts to the event time, reallocates rates and reschedules "
        "completion events. Rates remain constant between such events. This is exact within the "
        "continuous-fluid model, without fixed time steps; it is not an assertion that a real fabric is max-min fair [6].",
        "For Qwen3-32B, 64 layers, eight KV heads, head dimension 128 and two-byte KV entries imply "
        "2 × 64 × 8 × 128 × 2 = 262,144 KV bytes per token [10]. A 16,384-token prompt therefore "
        "contains 4 GiB of KV data. Under destination_missing, only blocks absent at the destination "
        "are timed; under full_prompt, every prompt token is transferred. There is no additional "
        "per-transfer bandwidth cap. The fixed-delay path remains available when contention is disabled.",
        "For candidate decode worker d, U(d) is the baseline active-block cost, R is request blocks, "
        "H(d) is estimated destination overlap, and T(d) is blocks to transfer. H is used only for "
        "destination_missing. The policy adds T(d) times the larger of source transmit count and "
        "destination receive count, weighted by w [5]. Weight zero recovers the baseline. Counts "
        "are exact and include planned transfers immediately; same-time decisions see prior bookings.",
        "The extra term estimates contention pressure in block units. It omits remaining bytes and "
        "the uncontended transfer cost, and count-based bottleneck estimates need not equal the "
        "progressive-filling completion prediction. The source count is common to candidates; when "
        "it dominates, destination congestion avoidance has little leverage. Different T(d) can "
        "still create a cache-related preference, so source-count dominance alone does not imply "
        "that all candidate costs or physical delays are equal."
    ], formula=dict(text="d* = argmin_d [U(d) + w T(d) max(n_tx(s), n_rx(d))]; T(d) = max(R - H(d), 0)",
                    tex=r"d^*=\arg\min_d\left[U(d)+wT(d)\max(n_{\rm tx}(s),n_{\rm rx}(d))\right],\quad T(d)=\max(R-H(d),0)."))
    section("3. Experimental contract", [
        "The simulated primary deployment has eight prefill and four decode workers; each worker "
        "represents TP=4. The nominal system has 40 GiB GPU capacity, prefill/decode block budgets "
        "439/534, 512-token blocks, sequence limit 256, and token budgets 40,960/2,048. Two nominal "
        "100 Gb/s links are represented by one 25 GB/s logical link. Their actual rail placement, "
        "protocols and fabric core are not modeled. Critically, forward timing is live op-level "
        "prediction from A100 80 GB tables for vLLM 0.14.0; changing a capacity/bandwidth overlay "
        "does not turn those measurements into A100 40 GB timings [9].",
        "The primary grid is 3 sharing constructions × 3 output distributions × 2 transfer modes "
        "× 4 load levels × 6 policy/reference settings = 432 configurations, with three paired seeds "
        "501–503 and 1,000 requests per run [7]. Prompts have 16,384 tokens. The 0/50/90 sharing "
        "labels mean 0/16/29 common hashes per 32-block prompt within 20 families; they are not "
        "measured hit rates. Outputs are 64, 400, or exactly half 64 and half 2,000 tokens. Arrivals "
        "are Poisson. Policies use w = 0, 0.25, 1, 4, 1000. A sixth setting uses weight zero with "
        "NIC sharing disabled, retaining the fixed transfer delay. This reference is neither zero "
        "communication nor an oracle: placement and subsequent queues can change.",
        "A separate weight-zero capacity search for each of the 18 workload/mode pairs used three "
        "seeds, bracketing and bisection. Within the 25%–90% arrival interval, a run passes if "
        "completed requests divided by arrivals are at least 0.95 and least-squares TTFT drift is "
        "at most 0.05 ms/ms. All seeds must pass at the lower endpoint. Initial brackets are narrowed "
        "to 10%, then checked at 2,000 requests and expanded when required. The primary grid uses "
        "30/50/70/90% of the lower endpoint. The 531 capacity runs establish finite-trace operational "
        "brackets, not asymptotic saturation; uncertainty in those brackets affects load labels. "
        "Capacity and grid use the same seed set, so that normalization is exploratory.",
        "The fixed supplemental matrix has 616 runs. The P:D campaign uses 8P4D, 6P6D and 4P8D "
        "with a constant 12-worker budget, identical offered traces across ratios, zero/high sharing, "
        "short/mixed outputs, loads 0.7/0.9 relative to the primary reference, weights 0/1/4 and "
        "five independent seeds 601–605: 360 runs. It deliberately retains overloaded ratios. "
        "The workload campaign uses Poisson controls, bursts, mixed prompts or pure-long outputs "
        "with seeds 601–603: 144 runs. Bursts compress each eight-second Poisson-arrival window "
        "into two seconds followed by six seconds without arrivals. Prompt mixes contain equal "
        "numbers of 4K and 32K requests; pure-long outputs contain 2,000 tokens. Their rates use "
        "the primary mixed-output reference, not independently normalized capacity estimates.",
        "The remaining 112 runs use 4,000 requests, seeds 601–607, both transfer modes and weights "
        "0/1/4 plus the no-contention reference for two selected cases: no-sharing mixed outputs "
        "and high-sharing short outputs at load 0.9. These choices were motivated by the primary "
        "results and are labeled selected follow-ups. The traces are regenerated for their lengths "
        "and are not nested prefixes of the 1,000-request traces; differences combine horizon "
        "and trace-realization effects rather than isolate a causal duration effect."
    ])
    section("4. Metrics and analysis", [
        "TTFT in this replay includes initial queueing, prefill, decode reservation wait, transfer "
        "and delivery of the first decode token. We also report transfer and reservation time, "
        "end-to-end latency, per-request mean ITL, achieved token-weighted cache hits and readmissions. "
        "A readmission is a preempt-and-readmit observation, not an independent count of all possible "
        "scheduler preemption actions. ITL comparisons use the mean of per-request ITLs, not a "
        "token-weighted tail-ITL metric. Percentiles use the nearest rank within each run.",
        "A gain is 100 × (baseline − candidate) / baseline on the same trace seed; positive is "
        "better, including ITL. We pair before taking medians and ranges. Undefined relative gains "
        "for zero baselines are retained as unavailable. We analyze both all requests and requests "
        "after the first 25% by arrival order. This exclusion describes later requests after the "
        "same cold startup; it does not rerun a prewarmed system or prove stationarity. Three-seed "
        "ranges are not confidence intervals, and duplicated no-sharing mode outcomes are not "
        "independent observations. No hypothesis significance tests are claimed.",
        "Supplemental decision logs expose active block load and NIC counts. Source-count dominance "
        "means a positive send count at least as large as every candidate receive count; it is a "
        "count diagnostic, not a measured bandwidth bottleneck. Memory imbalance is the router-view "
        "coefficient of variation across candidates, averaged over decisions. Transfer-interval "
        "occupancy is the union of reservation-to-activation intervals per worker divided by the "
        "whole replay horizon; it measures busy intervals, not achieved NIC bandwidth utilization. "
        "We also compare each request's selected decode worker with its paired baseline, including "
        "downstream changes caused by earlier choices.",
        "Because no TTFT SLO has been selected, the headline is paired latency under an explicit "
        "offered workload. We do not report a maximum SLO-compliant rate or goodput. This avoids "
        "treating the finite-trace capacity rule as an application latency objective."
    ])
    primary_rows = []
    for sharing in (0, 50, 90):
        for output in ("short", "400", "mixed"):
            for mode in ("destination_missing", "full_prompt"):
                a = find(**base_terms, sharing=sharing, output=output, mode=mode, load=.9, weight=1)
                b = find(**base_terms, sharing=sharing, output=output, mode=mode, load=.9, weight=4)
                primary_rows.append([str(sharing), output, "missing" if mode == "destination_missing" else "full",
                                     cell(a), cell(b), f'{a["all_itl_mean"]["median"]:+.2f}'])
    section("5. Primary results and hypotheses", [
        f'Table 1 includes every workload and transfer mode at load 0.9. High-sharing short requests '
        f'with destination-missing transfers give {cell(short)}% weight-1 TTFT p99 gain, whereas '
        f'no-sharing mixed requests give {cell(mixed)}%. Neither row establishes a universal winner. '
        "The complete paired CSV retains other loads, every weight, negative outcomes and the "
        "no-contention reference. Earlier bandwidth and decode-timing perturbations remain a "
        "separate exploratory campaign [8]; they are not pooled into this grid.",
        f'H1 (near-zero gain without sharing or with long outputs) is not a universal rule: the '
        f'no-sharing mixed row has a positive median but includes a regression. Short no-sharing '
        "results are much smaller. The pure-long follow-up is an explicit long-output stress check; "
        "its borrowed rate can overload decode capacity, so low NIC occupancy there is insufficient "
        "to predict TTFT benefit. Cache sharing alone does not determine whether counts help.",
        f'H2 (an inverted U with load) is not generally established. Among {len(curves)} primary '
        f'workload/mode/weight curves, only {interior_peaks} have a strict interior maximum at 0.5 or '
        "0.7 exceeding both endpoint medians. This is a descriptive shape check, not independent "
        "statistical evidence. The tested range stops below a finite-trace lower capacity endpoint "
        "and does not establish behavior under universal NIC saturation.",
        f'H3 (mixed outputs outperform either fixed length) is also conditional: mixed-output '
        f'median gains exceed both fixed-output medians in {mixed_wins}/{comparisons} matched '
        "sharing/mode/load/weight comparisons. Fractional loads use different absolute request "
        "rates across output distributions, so this comparison does not isolate output heterogeneity "
        "at equal offered rate. Mixed outputs can create memory/network disagreement without "
        "guaranteeing lower total latency.",
        f'H4 (very large w consistently worsens ITL and a middle weight is best) is not a general '
        f'ordering: weight 1000 has negative median mean-ITL gain in {itl_worse}/{len(weight1000)} '
        "primary conditions, with improvements or ties elsewhere. The recorded ITL and TTFT "
        "tradeoffs vary by workload. These are sensitivity weights, not a tuned production default."
    ], table=dict(caption="Table 1. Primary TTFT p99 gain at load 0.9, median [seed minimum, maximum] in %. Last column is median mean-ITL gain for weight 1; negative means ITL increased.",
                  headers=["Sharing", "Output", "Mode", "w=1 TTFT", "w=4 TTFT", "w=1 ITL"], rows=primary_rows),
       figure=dict(file="primary-load-curves", caption="Figure 1. Weight-1 primary TTFT p99 gain versus the finite-trace load reference. Lines show seed medians; shaded bands are ranges across three seeds, not confidence bands. All six workload/mode panels are shown."))
    ratio_rows, ratio_lookup = [], {}
    for sharing in (0, 90):
        for output in ("short", "mixed"):
            for p, d in ((8, 4), (6, 6), (4, 8)):
                r = find("ratio", scenario="poisson", sharing=sharing, output=output,
                         mode="destination_missing", load=.9, weight=1, contention=True, prefill=p, decode=d)
                ratio_lookup[sharing, output, p] = r
                ratio_rows.append([str(sharing), output, f"{p}P{d}D", cell(r),
                                   f'{r["baseline_stable_seeds"]}/5',
                                   f'{100*r["baseline_routing"]["sender_dominates_all"]:.1f}'])
    h8, h4 = ratio_lookup[90, "short", 8], ratio_lookup[90, "short", 4]
    m8, m6, m4 = (ratio_lookup[0, "mixed", p] for p in (8, 6, 4))
    section("6. P:D sensitivity and H5", [
        "H5 predicts less destination-routing opportunity when fewer prefill workers push congestion "
        "toward senders. Table 2 and Figure 2 test this with fixed total worker budget and paired "
        "offered traces. Count-based source pressure and latency gain are shown together; a worker "
        "ratio changes compute, memory and network demand simultaneously. The stability column "
        "flags ratios that no longer pass the primary finite-trace rule at the common offered rate.",
        "For high-sharing short outputs, moving from 8P4D to 4P8D changes mean source-count dominance "
        f'from {100*h8["baseline_routing"]["sender_dominates_all"]:.1f}% to '
        f'{100*h4["baseline_routing"]["sender_dominates_all"]:.1f}%, while the weight-1 median TTFT '
        f'p99 gain moves from {h8["all_ttft_p99"]["median"]:+.2f}% to {h4["all_ttft_p99"]["median"]:+.2f}%. '
        "This is directionally consistent with H5, but all five 4P8D baselines fail the finite-trace "
        f'stability rule. For no-sharing mixed outputs, gains change from {m8["all_ttft_p99"]["median"]:+.2f}% '
        f'through {m6["all_ttft_p99"]["median"]:+.2f}% to {m4["all_ttft_p99"]["median"]:+.2f}% '
        "while all baselines pass; source-count dominance stays small. These two checks "
        "show why allocation and compute/memory capacity must be considered alongside NIC counts.",
        "A source-count-dominated decision suppresses differences in destination concurrency, but "
        "does not prove the source NIC is the physical bottleneck. Candidate missing-block counts "
        "can differ, and max-min sharing depends on the full active graph. Thus H5 is tested as a "
        "conditional mechanism prediction rather than accepted solely from worker ratio. Gains "
        "that occur in overloaded baselines are reported as queue-sensitive simulations, not a "
        "capacity or deployment improvement. The results delimit H5 to the regimes in Table 2; "
        "they do not support a universal ranking of 8P4D, 6P6D and 4P8D."
    ], table=dict(caption="Table 2. Selected P:D follow-up at load 0.9 of the primary reference. Weight-1 gain is median [range] across five independent seeds. Stable is the number of baseline seeds passing the finite-trace rule. Source is mean baseline source-count-dominated decisions (%).",
                  headers=["Sharing", "Output", "P:D", "TTFT p99 gain (%)", "Stable", "Source (%)"], rows=ratio_rows),
       figure=dict(file="ratio-and-source-pressure", caption="Figure 2. P:D sensitivity at common offered traces. Left: weight-1 median TTFT p99 gain. Right: source-count-dominated baseline decisions. Lines connect allocations for the same synthetic workload; they do not isolate a physical NIC bottleneck."))
    robust_rows = []
    for sharing, output in ((0, "mixed"), (90, "short")):
        for mode in ("destination_missing", "full_prompt"):
            for weight in (1, 4):
                r = find("long_horizon", **base_terms, sharing=sharing, output=output, mode=mode,
                         load=.9, weight=weight)
                robust_rows.append([str(sharing), output, "missing" if mode == "destination_missing" else "full",
                                    str(weight), cell(r), cell(r, "post25_ttft_p99")])
    section("7. Startup and longer independent traces", [
        f'For the selected high-sharing short destination-missing case, the seven-seed 4,000-request '
        f'weight-1 gain is {cell(long_short)}% over all requests and '
        f'{cell(long_short, "post25_ttft_p99")}% after the first quarter. For the selected no-sharing '
        f'mixed case, the corresponding values are {cell(long_mixed)}% and '
        f'{cell(long_mixed, "post25_ttft_p99")}%. Table 3 retains both transfer modes and weights '
        "rather than highlight only the favorable comparison.",
        "The positive primary no-sharing mixed median does not replicate in these longer "
        "independent traces: its weight-1 median is negative over both all requests and post-startup "
        "requests. Conversely, high-sharing short destination-missing gains remain positive in all "
        "seven seeds. Full-prompt high-sharing short all-request gains remain near zero, while "
        "their post-startup gains are consistently positive. Thus a cold-session tail and a "
        "later-request tail answer different questions.",
        "All primary runs start cold. At 1,000 requests, p99 is determined by roughly ten tail "
        "requests; at 4,000 it is determined by roughly forty. A fixed number of cold requests "
        "therefore has a different influence. Arrival-order exclusion and longer independent "
        "traces expose that sensitivity, but neither proves steady-state convergence. In particular, "
        "different generated traces and seeds prevent attributing their full difference to run length. "
        "Large post-startup relative improvements can reflect a small baseline denominator or a "
        "queueing transition; the paired CSV retains absolute p99s and readmissions for interpretation."
    ], table=dict(caption="Table 3. Selected 4,000-request robustness checks, seven paired seeds. Gains are median [minimum, maximum] in %. Post25 excludes the first quarter of arrival-ordered requests without resetting the simulation.",
                  headers=["Sharing", "Output", "Mode", "w", "All TTFT p99", "Post25 TTFT p99"], rows=robust_rows))
    workload_rows = []
    for sharing in (0, 90):
        for scenario in ("poisson", "bursty", "prompt_mix", "long"):
            output = "long" if scenario == "long" else "mixed"
            r = find("workload", scenario=scenario, sharing=sharing, output=output,
                     mode="destination_missing", load=.9, weight=1, contention=True, prefill=8, decode=4)
            workload_rows.append([str(sharing), scenario, cell(r), cell(r, "all_transfer_p99"),
                                  f'{r["baseline_stable_seeds"]}/3',
                                  f'{r["baseline_readmissions"]:.0f}/{r["candidate_readmissions"]:.0f}'])
    burst = find("workload", scenario="bursty", sharing=0, output="mixed", mode="destination_missing",
                 load=.9, weight=1, contention=True, prefill=8, decode=4)
    prompt_mix = find("workload", scenario="prompt_mix", sharing=0, output="mixed", mode="destination_missing",
                      load=.9, weight=1, contention=True, prefill=8, decode=4)
    def med_metric(weight, *path):
        selected = [r for r in runs if r["campaign"] == "long_horizon" and r["sharing"] == 90 and
                    r["output"] == "short" and r["mode"] == "destination_missing" and
                    r["weight"] == weight and r["contention"]]
        values = []
        for r in selected:
            value = r["metrics"]
            for part in path: value = value[part]
            values.append(value)
        return st.median(values)
    section("8. Workload checks and mechanism", [
        "Table 4 includes the Poisson control and every workload variant at load 0.9 for weight 1; "
        "load 0.7 and weight 4 remain in the machine-readable results. Variants share request "
        "identities, prompt families and output construction where applicable, and each policy "
        "pair receives an identical trace. Bursts preserve nominal average load over complete "
        "eight-second windows but finite traces can end within a window. Mixed prompts increase "
        "mean input length and introduce extrapolated 32K timing; they are not a controlled "
        "equal-token-load experiment. Pure-long outputs can overload memory/decode capacity at "
        "the borrowed mixed-output rate. These limits are part of the interpretation.",
        "For the no-sharing bursty workload, weight 1 gives a median transfer p99 gain of "
        f'{burst["all_transfer_p99"]["median"]:+.2f}% but a TTFT p99 gain of {burst["all_ttft_p99"]["median"]:+.2f}%. '
        "The no-sharing prompt mix regresses in every tested weight-1 seed "
        f'(median gain {prompt_mix["all_ttft_p99"]["median"]:+.2f}%). The high-sharing prompt mix has a positive median '
        "but includes a regression. These outcomes make the scope of the conditional result "
        "clear: a transfer saving is neither necessary evidence of a total-latency saving nor "
        "a reason to omit the negative workloads.",
        "In the selected high-sharing short 4,000-request destination-missing runs, median achieved "
        f'prefill/destination hit rates are {100*med_metric(0,"all","prefill_hit"):.2f}%/'
        f'{100*med_metric(0,"all","destination_hit"):.2f}% for baseline and '
        f'{100*med_metric(1,"all","prefill_hit"):.2f}%/{100*med_metric(1,"all","destination_hit"):.2f}% for '
        f'weight 1. Receive-transfer busy-interval occupancy changes from a median '
        f'{100*med_metric(0,"transfer_interval_occupancy","rx_busy_fraction"):.2f}% to '
        f'{100*med_metric(1,"transfer_interval_occupancy","rx_busy_fraction"):.2f}%. '
        f'Averaged over seeds and decisions, selections of a busy receiver change from '
        f'{100*long_short["baseline_routing"]["chosen_busy_rx"]:.2f}% to '
        f'{100*long_short["candidate_routing"]["chosen_busy_rx"]:.2f}%; weight 1 chooses a strictly '
        f'non-minimal memory load on {100*long_short["candidate_routing"]["chosen_not_memory_min"]:.2f}% of decisions. '
        f'The median fraction of requests choosing a different worker from baseline is '
        f'{100*long_short["changed_decode_worker_fraction"]:.2f}%, '
        "illustrating large knock-on divergence from relatively few local memory tradeoffs. "
        f'Router-view memory CV changes from {long_short["baseline_routing"]["memory_cv"]:.4f} to '
        f'{long_short["candidate_routing"]["memory_cv"]:.4f}. These are simulation diagnostics '
        "for this selected case, not NIC telemetry or a claim that caching is held constant.",
        "Transfer savings alone do not establish TTFT improvement: reservation waits, prefill "
        "queues, readmissions and changed placement can move in the opposite direction. The "
        "retained paired evidence contains all of those latency components, achieved prefill and "
        "destination hits, receive/send busy-interval fractions, worker-choice differences and "
        "router memory dispersion. A worker-choice difference includes knock-on effects; only "
        "the decision-local block/cost comparison establishes that the chosen worker was not "
        "memory-minimal at that instant. A stable average memory signal and short-lived NIC "
        "counts can disagree, but exploiting that disagreement is not uniformly beneficial."
    ], table=dict(caption="Table 4. Selected workload checks at the borrowed primary load 0.9, destination_missing, weight 1; three paired seeds. TTFT and transfer gains are median [range] in %. Readmissions are median baseline/candidate counts.",
                  headers=["Sharing", "Variant", "TTFT p99 gain", "Transfer p99 gain", "Stable", "Readmit B/C"], rows=workload_rows))
    section("9. Validity and reproducibility", [
        "Hardware fidelity is unqualified. No A100 40 GB TP-4 or Slingshot measurements were "
        "obtained. The reported remote inventory exposes one A100 SXM 80 GB, with restricted memory "
        "query permissions and no demonstrated multi-node interconnect. Neither restricting its "
        "memory nor scaling a bandwidth number would validate the target system. The model also "
        "assumes instantaneous fair sharing, full duplex and a nonblocking fabric core; it excludes "
        "protocol setup, transport-specific incast, other NIC traffic and stale router telemetry.",
        "Operation tables use A100 80 GB and vLLM 0.14.0. Context-attention data stops at 16K, so "
        "the 32K prompt sensitivity extrapolates. Scheduler batch-mean queries lose per-request "
        "heterogeneity. Earlier corrected-scheduler evidence showed why recomputation must be "
        "charged on readmission [8]; preemption-heavy tails remain especially dependent on these "
        "unmeasured timing assumptions. Synthetic shared-prefix traces are not real chat or agent "
        "traces. Reported cache sharing is a trace construction; achieved cache hits are recorded "
        "separately and can change with placement and eviction.",
        "The experiment matrix is frozen in experiment-matrix.json before full supplemental "
        "execution. Every run checks request count, unique request identity, completion and every "
        "requested output token. Records bind source revisions, binary/config/trace/runner hashes "
        "and resolved timing identities. The primary archive also verifies 216 no-sharing mode "
        "pairs with identical summaries and one repeated run with byte-identical raw records [7]. "
        "These checks establish internal consistency, not measured hardware accuracy.",
        "The final directory contains compact reductions, paired CSV/JSONL, figures, HTML/PDF and "
        "standard LaTeX source, plus scripts to rebuild the analysis and rerun simulations. Raw "
        "per-request records and decision logs are retained locally under ignored cases directories; "
        "their hashes and reductions are tracked. Compact-evidence reanalysis requires no GPU and "
        "does not independently recheck raw records. Full reproduction reruns the native harness "
        "to regenerate them, with the documented matching source environment."
    ])
    section("10. Conclusions", [
        "Instantaneous transfer counts sometimes carry useful placement information beyond active "
        "KV blocks, but this count heuristic does not consistently improve end-to-end request "
        "behavior. Benefits depend on the workload, transfer accounting, sender/receiver pressure, "
        "decode capacity and startup treatment. The completed grid rejects a universal weight or "
        "simple cache/output-length rule; the selected robustness checks delimit rather than "
        "erase that conditional finding.",
        "The completed deliverable is a reproducible simulation sensitivity study with positive, "
        "negative and null outcomes. Target-hardware timing and transport measurements, matched "
        "serving validation, real workload traces and stale/partial network information are future "
        "extensions. No SLO-compliant serving capacity or ASPIRE 2A accuracy is claimed."
    ])
    section("AI assistance", [
        "AI coding agents assisted code inspection, implementation, experiment execution, evidence "
        "reduction, figure generation and report drafting. Validation consists of the explicit "
        "checks and reproducible evidence described above. No new target GPU or network "
        "measurement was performed for this final simulation study."
    ])
    summary = dict(evaluation_runs=len(runs), evaluation_requests=sum(r["n"] for r in runs),
                   primary_runs=sum(r["campaign"] == "primary" for r in runs), supplemental_runs=sum(r["campaign"] != "primary" for r in runs),
                   h2_interior_peaks=interior_peaks, h2_curves=len(curves), h3_mixed_wins=mixed_wins,
                   h3_comparisons=comparisons, h4_itl_regression_conditions=itl_worse, h4_conditions=len(weight1000))
    return dict(title=TITLE, subtitle=SUBTITLE, authors=AUTHORS, abstract=abstract,
                sections=sections, references=REFERENCES, summary=summary)


def html_report(doc):
    def text(s):
        return re.sub(r"\[(\d+)\]", lambda m: f'<a href="#ref{m[1]}">[{m[1]}]</a>', html.escape(s))
    body = [f'<header><h1>{html.escape(doc["title"])}</h1><p class="subtitle">{doc["subtitle"]}</p><p>{doc["authors"]}</p><p class="date">Final simulation study · December 6, 2026</p></header>',
            '<section class="abstract"><h2>Abstract</h2><p>' + text(doc["abstract"]) + '</p></section>']
    for section in doc["sections"]:
        body.append('<section><h2>' + section["title"] + '</h2>')
        body.extend('<p>' + text(p) + '</p>' for p in section["paragraphs"])
        if section["formula"]:
            body.append('<pre class="formula">' + html.escape(section["formula"]["text"]) + '</pre>')
        if section["table"]:
            t = section["table"]
            body.append('<div class="table"><p class="caption">' + text(t["caption"]) + '</p><table><thead><tr>')
            body.extend('<th>' + text(x) + '</th>' for x in t["headers"])
            body.append('</tr></thead><tbody>')
            body.extend('<tr>' + ''.join('<td>' + text(x) + '</td>' for x in row) + '</tr>' for row in t["rows"])
            body.append('</tbody></table></div>')
        if section["figure"]:
            f = section["figure"]
            body.append(f'<figure><img src="{f["file"]}.png" alt="{html.escape(f["caption"])}"><figcaption>{text(f["caption"])}</figcaption></figure>')
        body.append('</section>')
    body.append('<section class="references"><h2>References</h2><ol>')
    body.extend(f'<li id="ref{i}">{html.escape(title)} <a href="{url}">{html.escape(url)}</a></li>' for i, (title, url) in enumerate(doc["references"], 1))
    body.append('</ol></section>')
    css = '''@page {size:Letter;margin:0.65in 0.7in;}*{box-sizing:border-box}body{font:10.5pt/1.36 Georgia,"Times New Roman",serif;color:#17202b;max-width:7.1in;margin:0 auto}header{text-align:center;margin-bottom:22pt}h1{font-size:23pt;line-height:1.12;margin:12pt 0}h2{font-size:13pt;break-after:avoid;margin-top:17pt;margin-bottom:6pt}p{margin:0 0 8pt;text-align:justify;orphans:3;widows:3}header p{text-align:center}.subtitle{font-size:15pt;color:#36516c}.date{font-size:9pt;color:#53616e}.abstract{border-top:1px solid #a6b3c0;border-bottom:1px solid #a6b3c0;padding:0 10pt 7pt}.abstract p{font-size:10pt}.formula{font-size:8.5pt;white-space:pre-wrap;background:#f1f4f6;padding:9pt}table{width:100%;border-collapse:collapse;font:8pt/1.3 Arial,sans-serif;margin-bottom:12pt}th{border-top:1px solid;border-bottom:1px solid;text-align:left;padding:5pt 3pt}td{padding:4pt 3pt;border-bottom:.3pt solid #d5dce3;white-space:nowrap}tr{break-inside:avoid}thead{display:table-header-group}.caption,figcaption{font:9pt/1.3 Arial,sans-serif;color:#2d3e4e;text-align:left;margin:7pt 0}figure{margin:12pt 0;break-inside:avoid}figure img{width:100%;display:block}a{color:#214f76;text-decoration:none}.references{font-size:9pt}.references li{margin-bottom:6pt;overflow-wrap:anywhere}.table{margin-top:12pt;break-inside:avoid} @media screen{body{padding:30px 0}html{background:#eef1f4}body{background:white;box-shadow:0 2px 20px #b7c0c8;max-width:8.5in;padding:0.7in}}'''
    return '<!doctype html><html lang="en"><meta charset="utf-8"><title>' + html.escape(doc["title"]) + '</title><style>' + css + '</style><body>' + ''.join(body) + '</body></html>'


def tex_report(doc):
    def text(s):
        substitutions = {"\\":r"\textbackslash{}", "&":r"\&", "%":r"\%", "$":r"\$", "#":r"\#", "_":r"\_", "{":r"\{", "}":r"\}", "~":r"\textasciitilde{}", "^":r"\textasciicircum{}"}
        s = ''.join(substitutions.get(c, c) for c in s)
        s = s.replace("×", r"$\times$").replace("–", "--").replace("−", "-").replace("·", r"$\cdot$")
        return re.sub(r"\[(\d+)\]", lambda m: r"\cite{ref" + m[1] + "}", s)
    lines = [r"% SPDX-License-Identifier: Apache-2.0", r"\documentclass[10pt,letterpaper]{article}",
             r"\usepackage[margin=0.75in]{geometry}", r"\usepackage[T1]{fontenc}", r"\usepackage{lmodern,amsmath,booktabs,graphicx,hyperref}",
             r"\usepackage[utf8]{inputenc}", r"\hypersetup{hidelinks}", r"\setlength{\emergencystretch}{3em}",
             r"\title{" + text(doc["title"]) + r"\\\large " + text(doc["subtitle"]) + "}",
             r"\author{" + text(doc["authors"]) + "}", r"\date{December 6, 2026}", r"\begin{document}\maketitle",
             r"\begin{abstract}" + text(doc["abstract"]) + r"\end{abstract}"]
    for s in doc["sections"]:
        title = re.sub(r"^\d+\. ", "", s["title"])
        lines.append(r"\section{" + text(title) + "}")
        lines.extend(text(p) + "\n" for p in s["paragraphs"])
        if s["formula"]: lines.append(r"\[" + s["formula"]["tex"] + r"\]")
        if s["table"]:
            t = s["table"]
            lines += [r"\begin{table}[htbp]\centering\scriptsize", r"\caption{" + text(re.sub(r"^Table \d+\. ", "", t["caption"])) + "}",
                      r"\begin{tabular}{" + "l" * len(t["headers"]) + r"}\toprule",
                      " & ".join(text(x) for x in t["headers"]) + r"\\\midrule"]
            lines.extend(" & ".join(text(x) for x in row) + r"\\" for row in t["rows"])
            lines += [r"\bottomrule\end{tabular}\end{table}"]
        if s["figure"]:
            f = s["figure"]
            lines += [r"\begin{figure}[htbp]\centering\includegraphics[width=\linewidth]{" + f["file"] + ".pdf}",
                      r"\caption{" + text(re.sub(r"^Figure \d+\. ", "", f["caption"])) + r"}\end{figure}"]
    lines.append(r"\begin{thebibliography}{10}")
    lines.extend(r"\bibitem{ref" + str(i) + "}" + text(title) + r" \url{" + url + "}" for i, (title, url) in enumerate(doc["references"], 1))
    lines += [r"\end{thebibliography}", r"\end{document}"]
    return "\n".join(lines) + "\n"


def main():
    doc = document()
    (HERE / "report-data.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    (HERE / "final-report.html").write_text(html_report(doc))
    (HERE / "final-report.tex").write_text(tex_report(doc))
    (HERE / "study-summary.json").write_text(json.dumps(doc["summary"], indent=2) + "\n")
    print(json.dumps(doc["summary"], indent=2))


if __name__ == "__main__":
    main()
