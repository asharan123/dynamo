<!-- SPDX-License-Identifier: Apache-2.0 -->

# Nominal A100 40 GB primary sensitivity study

These are simulations using A100 **80 GB operation profiles**, a nominal 40 GiB capacity/bandwidth overlay, and a 25 GB/s logical full-duplex NIC per worker. They are not measured predictions for A100 40 GB or Slingshot.

## Scope and method

The complete grid contains **432 configurations × 3 paired seeds = 1,296 runs**, each with 1,000 requests: 3 prompt-sharing constructions × 3 output distributions × 2 transfer modes × 4 loads × 6 policy/reference settings. The six settings are contention with weights 0, 0.25, 1, 4, 1000, plus weight 0 with contention disabled. All use 8P4D, Qwen3-32B TP-4 workers, 16,384-token prompts, Poisson arrivals, and seeds 501–503. Sharing labels 0/50/90 mean 0/16/29 common blocks out of 32 within each of 20 prompt families; they are not achieved cache-hit rates. Output distributions are 64, 400, or an exact half 64 / half 2,000 tokens.

Each workload and transfer mode has its own weight-zero contention capacity bracket. A run passes the finite-trace stability rule when completions divided by arrivals during the 25%–90% arrival interval are at least 0.95 and least-squares TTFT drift is at most 0.05 ms/ms. All three seeds must pass. An exponential search and bisection initially narrow the stable/unstable bracket to 10%; endpoints are then checked at 2,000 requests and expanded if required. The grid uses 30/50/70/90% of the lower endpoint. This operational rule and finite horizons do not prove asymptotic saturation. Longer runs or alternative tolerances may shift the knee.

**TTFT SLO is undecided.** No SLO-constrained maximum rate or hardware accuracy is claimed. The no-contention rerun retains the fixed transfer delay and removes modeled NIC sharing; it is neither a zero-transfer oracle nor a bound on policies.

Every replay is checked for exactly 1,000 completed requests with every requested output token. Traces, configs, per-request records, logs and timing provenance remain under ignored `cases/`; tracked JSONL retains summaries, capacity diagnostics, trace/config/binary/script hashes, resolved timing identities and artifact paths. Three seeds give ranges, not confidence intervals. Means and p99s are per run; reported gains are paired before computing their median. Runs begin with cold caches and reported metrics include startup and all 1,000 requests. The same seed set is used for the capacity search and grid; capacity normalization is exploratory rather than an independent held-out calibration.

## Finite-trace capacity brackets

| Sharing | Output | Transfer mode | Stable / unstable req/s |
|---:|---|---|---:|
| 0 | short | destination_missing | 5.000 / 5.500 |
| 0 | short | full_prompt | 5.000 / 5.500 |
| 0 | 400 | destination_missing | 5.000 / 5.500 |
| 0 | 400 | full_prompt | 5.000 / 5.500 |
| 0 | mixed | destination_missing | 2.000 / 2.338 |
| 0 | mixed | full_prompt | 2.000 / 2.338 |
| 50 | short | destination_missing | 6.750 / 8.000 |
| 50 | short | full_prompt | 6.750 / 8.000 |
| 50 | 400 | destination_missing | 5.850 / 7.000 |
| 50 | 400 | full_prompt | 5.850 / 7.000 |
| 50 | mixed | destination_missing | 2.125 / 2.250 |
| 50 | mixed | full_prompt | 2.125 / 2.250 |
| 90 | short | destination_missing | 16.200 / 19.000 |
| 90 | short | full_prompt | 15.000 / 19.360 |
| 90 | 400 | destination_missing | 6.500 / 7.000 |
| 90 | 400 | full_prompt | 6.500 / 7.000 |
| 90 | mixed | destination_missing | 2.125 / 2.723 |
| 90 | mixed | full_prompt | 2.375 / 2.500 |

## All workloads at 90% of the lower capacity endpoint

TTFT p99 gain in percent; positive means improvement versus weight zero on the same trace. Cells show median [minimum, maximum] across three seeds. This table includes every workload at this load; other loads and all weights are in `paired-results.csv` and the JSON file with per-seed metric gains.

| Sharing | Output | Mode | Weight 1 | Weight 4 | No contention |
|---:|---|---|---:|---:|---:|
| 0 | short | destination_missing | +0.37 [+0.11, +0.62] | +0.27 [+0.01, +0.68] | +2.86 [+2.80, +3.44] |
| 0 | short | full_prompt | +0.37 [+0.11, +0.62] | +0.27 [+0.01, +0.68] | +2.86 [+2.80, +3.44] |
| 0 | 400 | destination_missing | +0.07 [-0.02, +0.52] | -0.20 [-0.21, +0.21] | +2.89 [+2.59, +2.93] |
| 0 | 400 | full_prompt | +0.07 [-0.02, +0.52] | -0.20 [-0.21, +0.21] | +2.89 [+2.59, +2.93] |
| 0 | mixed | destination_missing | +4.27 [-3.11, +15.42] | -2.37 [-2.77, +19.34] | -5.16 [-6.66, +5.94] |
| 0 | mixed | full_prompt | +4.27 [-3.11, +15.42] | -2.37 [-2.77, +19.34] | -5.16 [-6.66, +5.94] |
| 50 | short | destination_missing | +0.01 [-1.14, +0.03] | +0.56 [-0.02, +2.22] | +1.57 [+1.30, +4.86] |
| 50 | short | full_prompt | +0.77 [+0.44, +1.55] | +0.70 [+0.70, +1.69] | +4.89 [+4.05, +6.41] |
| 50 | 400 | destination_missing | +1.78 [-1.71, +8.67] | +1.89 [-2.12, +8.25] | +2.33 [-1.15, +9.30] |
| 50 | 400 | full_prompt | +0.69 [-0.34, +4.01] | +0.69 [-0.22, +1.32] | +0.80 [-0.57, +4.21] |
| 50 | mixed | destination_missing | +0.07 [-0.03, +22.47] | +0.46 [-0.21, +22.73] | +0.24 [+0.00, +22.39] |
| 50 | mixed | full_prompt | +0.15 [+0.12, +0.30] | -1.78 [-4.51, +0.26] | +0.41 [+0.24, +0.56] |
| 90 | short | destination_missing | +4.54 [+2.76, +5.25] | +4.53 [+2.66, +5.54] | +4.48 [+4.10, +6.47] |
| 90 | short | full_prompt | -0.35 [-0.64, +0.51] | -0.29 [-0.37, +2.15] | +13.50 [+10.98, +16.11] |
| 90 | 400 | destination_missing | +4.59 [-2.23, +4.82] | +0.73 [-2.23, +4.72] | +0.79 [-0.15, +10.21] |
| 90 | 400 | full_prompt | +0.90 [-0.16, +2.10] | +0.90 [-0.95, +4.87] | +4.58 [+0.00, +6.69] |
| 90 | mixed | destination_missing | +0.28 [+0.00, +0.89] | +0.28 [+0.00, +0.89] | +0.02 [+0.00, +0.13] |
| 90 | mixed | full_prompt | +0.17 [-0.10, +0.72] | +0.39 [-0.07, +0.66] | +0.07 [+0.04, +0.07] |

The benefit remains conditional. At 90% load with high-sharing short outputs, weight 1 gives a destination-missing TTFT p99 gain of +4.54% median (+2.76 to +5.25% across seeds). In full-prompt mode its median gain is -0.35%, while the weight-zero no-contention rerun gives +13.50%. With mixed outputs and no sharing, weight 1 gives +4.27% median but ranges from -3.11% to +15.42%; weight 4 gives -2.37% median. These highlighted comparisons are selected from the complete table, not a universal policy ranking. The mixed no-sharing no-contention rerun itself gives -5.16% median gain. Placement and downstream queueing change between runs; this reference is not a performance bound.

## Hardware measurements and next qualification

Hardware execution remains pending on the user's machine. `hardware_inventory.py` records runtime and topology before selecting separate prefill/decode FPM profiles. `transfer_probe.py` supplies paired-node, incast and duplex GPU transfer probes with TP-4 sharding and payload verification; its NCCL transport must be identified from the retained logs. It has not been GPU-tested here and does not establish NIXL performance or max-min fairness. See `HARDWARE.md` and `onboarding-checkpoint.json`.
