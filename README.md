# Exact-Subsection Retrieval for the IPC–BNS Transition with Citation Checking

SMARTCOM 2027 paper 1741 — research code and local validation interface.

## Start the interface on Windows
Open Reviewer_Validation and double-click START_VALIDATION.cmd. The browser opens at http://127.0.0.1:8765/. Enter independent assessments, validate, and download reports. The server binds to localhost. Use only authorized, de-identified practitioner queries. Saved reviewer sessions are excluded from this package.

## Research code
- primary/run_ipc_bns_experiments.py: original experiments.
- primary/run_offense_373.py: offense-only sensitivity study.
- primary/: timing, statistical diagnostics, plotting and archival manuscript scripts.
- supplementary/: statutory and routing experiments and documentation.
- Reviewer_Validation/: browser interface, server and practitioner evaluator.

Install requirements.txt and use locally cached model checkpoints, including BGE-small. Model weights are not included. Run research scripts from their respective directories. Historical manuscript tooling may require adapting archived local paths.

The private ZIP includes source datasets and statutory snapshots. Git ignores these inputs pending redistribution review. See supplementary/license_verification.json for recorded attribution. The package excludes actual practitioner submissions, reviewer sessions and credentials. The routing experiments evaluate prototype decisions and local loopback behavior.
