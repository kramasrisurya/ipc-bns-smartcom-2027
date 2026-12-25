# Number-to-file map

| Number or figure | Named evidence |
|---|---|
| Abstract, Tables 1–2, Fig. 2, paired intervals and tests | `ipc_bns_results.json`; `run_ipc_bns_experiments.py`; `clean_build/plot_results.py` |
| 542 crosswalk rows; 423 matched rows, 373 Offense and 50 Description | `ipc_bns_results.json`, `data/concord.csv`, `data/kaggle-ipc.zip` |
| 373-row sensitivity values | `ipc_bns_results_373.json`; `run_offense_373.py` |
| Table 3 verified-guard values and Fig. 3(a) | `ipc_bns_results.json` → `cross_validation.verified_guard.stress` |
| Heading-only disagreement examples | `heading_probe_trace.json`; `trace_heading.py` |
| Fixed-threshold routing, Fig. 3(b) | `ipc_bns_results.json` → `routing` |
| Out-of-fold routing and 30 loopback POSTs | `ipc_bns_results.json` → `routing_oof`, `cross_validation.routing_folds` |
| A/L/F ablations and 70 false external decisions | `phase_recheck_results.json`; `phase_recheck.py` |
| Table 5 six general methods | `ipc_bns_results.json` → `latency_end_to_end_ms` |
| Table 5 Key-only and Syntax-guard microbenchmarks; hardware/versions | `timing_key_guard.json`; `rerun_key_guard_timing.py` |
| Official Act No. 45 of 2023 | India Code, `https://www.indiacode.nic.in/bitstream/123456789/20062/1/a202345.pdf`, accessed 17 December 2026 |

The full table values and all five stress slices were checked by `verify_revision.py`. The figure plotting code was inspected to confirm it reads the specified JSON fields. Results are measured agreement with the secondary concordance, not an official legal validation.

| Kaggle dataset identity | `kaggle_source_verification.json`: downloaded `ipc_sections.csv` and local CSV share SHA-256 `66b8183aea37ae657f48a665bd4285f0609f63f60a9c8a0cb406f073d9d8eb50` |
