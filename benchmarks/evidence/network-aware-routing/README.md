<!-- SPDX-License-Identifier: Apache-2.0 -->

# Network-aware decode-routing study

The completed **simulation sensitivity study** is in
[2026-12-06-final-study](2026-12-06-final-study/README.md).

- [Final report (PDF)](2026-12-06-final-study/final-report.pdf)
- [Final report (HTML)](2026-12-06-final-study/final-report.html)
- [Self-contained LaTeX source](2026-12-06-final-study/final-report.tex)
- [Paired numerical evidence](2026-12-06-final-study/paired-metrics.csv)
- [Reproduction and scope](2026-12-06-final-study/README.md)

The final analysis covers 1,912 latency runs and 2,248,000 requests, plus the
earlier 531 capacity-search runs. It includes the complete primary grid and
selected independent-seed P:D, workload and longer-trace checks. The result is
conditional: receive-aware routing can help, but improvements do not generalize
across all workloads or seeds, and transfer savings can accompany worse TTFT.

The [primary grid](2026-12-05-primary-grid/REPORT.md) and the
[earlier corrected-scheduler rerun](2026-11-06-nominal-a100-40/edcbc713-rerun/REPORT.md)
remain as historical evidence. They should not be confused with the final
robustness analysis.

Target A100 40 GB TP-4 / Slingshot validation is unqualified. No TTFT SLO was
selected, so the study makes no SLO-compliant serving-capacity claim. Hardware
onboarding remains separate in
[the checkpoint](2026-12-05-primary-grid/onboarding-checkpoint.json).
