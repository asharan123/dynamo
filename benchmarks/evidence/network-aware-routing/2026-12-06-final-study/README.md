<!-- SPDX-License-Identifier: Apache-2.0 -->

# Completed CPU simulation study

Start with **[final-report.pdf](final-report.pdf)** or [the HTML report](final-report.html).
The standard [LaTeX source](final-report.tex) is self-contained: no `report2.cls`
or external bibliography file is needed. Run LaTeX from this directory so it
finds the two PDF figures. The distributed PDF is rendered from HTML; LaTeX
compilation was not available on the experiment host.

The completed scope is a **simulation sensitivity study**, with no target-hardware
accuracy or SLO-compliant capacity claim. The TTFT SLO remains undecided. Actual
A100 40 GB TP-4 / Slingshot validation is an optional extension, not evidence
provided by these CPU runs.

## What is complete

- 531 earlier finite-trace capacity-search runs and the full 432-configuration
  primary grid across three seeds: 1,296 latency runs, including no-contention
  references. The original evidence remains unchanged in the neighboring
  `2026-12-05-primary-grid` directory.
- 360 selected P:D-ratio simulations with five independent seeds, 144 workload
  checks including Poisson controls, bursts, 4K/32K prompts and pure-long outputs,
  and 112 selected 4,000-request checks with seven independent seeds.
- In total, 1,912 latency runs / 2,248,000 completed requests, reduced into 1,500
  paired policy/reference comparisons. Counts exclude the capacity search.
- H1–H5 analysis, all-request and post-startup tails, ITL/end-to-end latency,
  readmissions, achieved cache hits, transfer-interval occupancy, router memory
  dispersion, worker-choice differences and source-count pressure.
- Publication figures, final report, machine-readable evidence, validation and
  CPU-only reproduction scripts. No new runtime, engine or scorer code changes.

The main result is conditional. In the selected longer independent traces,
high-sharing short destination-missing requests retain positive weight-1 TTFT
p99 gains in all seven seeds (median **+3.66%**). The no-sharing mixed case has
median **−5.83%**, despite a positive primary-grid median. Bursty and prompt-mix
checks retain regressions. Read the tables and ranges before selecting a policy.

## Reanalyze the tracked evidence without raw records

Use Python with Matplotlib (already present in the matching `.hpn-venv`):

```bash
HPN_PYTHON=/absolute/path/to/.hpn-venv/bin/python
"$HPN_PYTHON" analyze.py --from-metrics
"$HPN_PYTHON" build_report.py
"$HPN_PYTHON" -m unittest discover -s . -p test_analysis.py
"$HPN_PYTHON" validate.py
```

`all-metrics.jsonl` is the tracked per-run reduction, including raw-file hashes,
request-ID fingerprints and decode placements. `paired-metrics.csv` and JSONL
contain individual seed gains, absolute TTFT p99s, readmissions and mechanism
diagnostics. `aggregated-metrics.json` groups pairs by condition, preserving
medians and ranges. Reanalysis checks those reductions; it does not independently
verify raw token completion or recompute them from request records.

The two figure scripts write PNG and vector PDF. `report-data.json` is the
renderer's structured input; `study-summary.json` records study counts and the
descriptive hypothesis checks. Numeric gains in the report are generated from
the evidence. Positive gains mean improvement, including ITL; undefined relative
gains with zero baselines remain unavailable.

To render the regenerated HTML to PDF with Chrome:

```bash
google-chrome --headless --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$PWD/final-report.pdf" "file://$PWD/final-report.html"
```

The browser name/path is platform-specific. This rendering needs no serving GPU.

## Full native replay reproduction

Build the live harness and matching AISimulate environment as described in
`../../../../lib/mocker/examples/hpn_calibration/README.md` (from the Dynamo
root: `lib/mocker/examples/hpn_calibration/README.md`). Use AISimulate source
`edcbc713ed65bf1c66a2fb3969523ee3cf77fc1a`; the setup script's `.hpn-venv.source`
stamp must match. Use the native release harness with `ais-live`, never a
synthetic-timing substitute. The original setup script expects sibling Dynamo
and AISimulate checkouts; this experiment host uses nested Dynamo plus the
`aisimulate -> .` symlink described in the earlier hardware runbook.

Preview the full run before execution:

```bash
"$HPN_PYTHON" reproduce.py --ais-root /absolute/path/to/aisimulate \
  --python "$HPN_PYTHON" --output-dir /absolute/path/to/new-cpu-reproduction
```

Add `--run --jobs 4` to execute. The output directory must be new. The driver
rebuilds the release native harness, reruns the primary capacity search and grid,
then the supplemental matrix, raw reductions, figures and report. It supplies
explicit checkout/output locations to the archived preparation code and records
its own source hashes in `reproduction-plan.json`. This avoids treating retained
capacity metadata or old result files as proof of a fresh run. A changed source,
environment or binary needs a new output directory. A fresh-directory native
smoke run (`--run --smoke`) rebuilt the harness, executed two paired 1,000-request
cases, reduced their raw evidence and passed pairing/identity checks. Its receipt
is retained in `reproduction-smoke.json`. The complete matrix was not repeated
through the new wrapper after its components had already completed this study.

To inspect the original raw reductions on this experiment machine, run
`analyze.py --reuse-primary`; omit that flag to recompute the primary reductions
too. Raw configurations, traces, requests, timing records and supplemental
decision logs remain under the ignored `cases/` directories. They are several
GB and are not distributed in Git. Fresh native reproduction regenerates them.

## Interpretation and remaining extensions

Primary capacity uses three finite traces with a doubled-length check, not an
asymptotic stability proof. Supplemental ratio and workload loads reuse primary
reference rates; the report explicitly flags overloaded baselines. The longer
traces are independent realizations, not nested prefixes. Post25 removes the
first quarter of requests from analysis without changing startup state. Busy
transfer intervals are not physical bandwidth-utilization measurements.

Actual target timing/transport collection, matched serving validation, production
chat/agent traces and delayed/partial NIC telemetry remain future extensions.
The existing hardware tools and onboarding checkpoint remain available in the
neighboring primary directory; prefill/decode target collection is still at
stage 2, with no accepted exact profiles. The reported remote inventory exposed
one A100 80 GB and did not establish access to the required TP-4 or Slingshot
allocation. It is not used to claim target-hardware accuracy.

The final report replaces the earlier draft's unfinished evaluation plan with
this bounded completed study. It retains the supplied author list and describes
AI assistance; it makes no new unverified individual contribution assignments.
The original `paper.tex` and `paper_phase2.tex` outside this Dynamo repository
were preserved.
