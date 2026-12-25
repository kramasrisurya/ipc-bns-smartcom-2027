# Paper 1741 validation guide

Open Review_Interface.html locally in a browser. Use only approved, irreversibly de-identified questions. The HTML stores entries in memory and exports them as files, without posting questions to any server.

Legal review: Send the HTML file alone to a qualified independent reviewer. The page lists IPC numbers and headings but hides the stored BNS answers. Ask the reviewer to use the linked government statutes and record the full BNS locators, version/date, correspondence judgment, textual evidence and differences. Use separate exports for each reviewer. Send the saved JSON or CSV back for analysis. Prefer attention to ambiguous or split mappings, including IPC 415, 420, 498A, 506 and 302, and deletion labels 377 and 124A. These are illustrative priorities; do not treat their judgments as representative of all 542 rows.

Routing: Ask a practitioner to supply distinct questions from actual practice, with no identifiers or potentially identifying details. They should independently classify each as confidential, public within the local statutory index, or public outside it. Anonymous matter/template groups help detect repeated examples. The interface requires authorization and independent-label attestation. Export practitioner_queries.json. Neither the form nor the evaluation sends these questions to an external service.

Evaluate locally, using the previously fitted protocol: python evaluate_practitioner_queries.py practitioner_queries.json
Requires the original cached BGE model and Python packages from the prior experiment. No new model download is permitted. The evaluator reports precision, recall, F1, confusion counts, confidential-selection rate, and group counts. Undefined metrics are left null. It saves row indices and decisions, not query text.

Only naturally occurring, independently labeled examples can complete the corresponding reviewer request. Synthetic probes are already reported in the manuscript. Independent author and practitioner judgments must come from the people performing the review.

## Integrated local app
Double-click START_VALIDATION.cmd and keep the terminal running. The default browser opens http://127.0.0.1:8765. Use START_SEPARATE_REVIEWER.cmd for independent second reviewers. The app saves CSV and JSON automatically into Saved_Results. Lock the legal assessment before seeing crosswalk agreement, and use Run routing validation for actual de-identified practitioner examples. Export the validation reports from the interface. Shut the terminal when finished. File-only mode can export data but cannot invoke Python. Previously saved file-only entries remain in their original open tab until exported or refreshed.
