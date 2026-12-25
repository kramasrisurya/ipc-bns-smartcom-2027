# Number-to-script map

| Reported result | Source | Computation |
|---|---|---|
| 542 crosswalk rows; 423 matched rows, 373 Offense, 50 Description | `ipc_bns_results.json`, `data/concord.csv`, `data/kaggle-ipc.zip` | `run_ipc_bns_experiments.py`: cohort construction and taxonomy |
| Tables 1–2, Fig. 2; row and IPC-key-cluster CIs; corrected p-values | `ipc_bns_results.json` | `run_ipc_bns_experiments.py`: matched retrieval, grouped validation, bootstrap and Holm correction |
| 373-row sensitivity results | `ipc_bns_results_373.json` | `run_offense_373.py`: same pipeline with all missing-Offense rows excluded |
| Table 3 heading-only disagreement, IPC 334 and IPC 456 | `heading_probe_trace.json` | `trace_heading.py`: exact-heading rule and BM25–BGE RRF fallback |
| Table 4 and threshold/condition ablations | `ipc_bns_results.json`, `phase_recheck_results.json` | `run_ipc_bns_experiments.py`, `phase_recheck.py` |
| Table 5 timing, 40 citation queries repeated three times | `ipc_bns_results.json` (`latency_end_to_end_ms`) | `run_ipc_bns_experiments.py`: live query execution, index/model loading excluded |
| Fig. 3 | `ipc_bns_results.json` | `clean_build/plot_results.py` |

The 100 stress probes and 120 routing fixtures are deterministic constructed controls, not independent practitioner-written queries. The human-query evaluation script has no claimed result.
