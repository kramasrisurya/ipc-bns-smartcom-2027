# SmartCom paper 1741 | private verification files

The camera-ready source ZIP is separate. This archive is for the authors. This private evidence archive contains the source snapshots used, both original and supplementary experiment outputs, and the source licensing record. Hashes are in manifest.json.

1. Extract the archive. The supplementary folder contains data/concord.csv and data/kaggle-ipc.zip. Use the locally cached BAAI/bge-small-en-v1.5 checkpoint and the listed dependencies.
2. Check the supplied NCRB, MHA and BPR&D file hashes before reproducing the snapshot. The original experiment files are under primary/.
3. From supplementary/, run python statute_compare.py for the new hybrid scores and locator check. It also saves a local cache of original routing vectors. Run python summary.py for bootstrap and source-page checks. Run python gate_check.py for the new wording challenge and an ephemeral loopback receiver. No external requests occur during scoring. Event IDs, timestamps, ports and keyed digests vary. The key is randomly generated in memory. Fixture grants are for testing.
4. The event log contains metadata only. Synthetic probe texts and scores are stored separately in the new_rows array of gate_results.json. The receiver listens only on 127.0.0.1. Test controls validate grant presence, body integrity and destination checks. No live client authorization was measured.
5. Give one blank independent_review file to each reviewer, without the crosswalk, text_checks.csv or automated suggestions. Ask for versioned statutory citations, mapping rationale, exceptions and an uncertainty decision on each key. Have a third lawyer resolve disagreements after both sheets are locked. Do not supply real names or unredacted client files for routing tests. The forms are blank. No expert grades are included.

Sources
https://www.mha.gov.in/files/documents/250883_english_01042024.pdf
https://bprd.mha.gov.in/uploads/pdf/Final_BNS.pdf
https://www.ncrb.mha.gov.in/uploads/SankalanPortal/ChaptersBNS.html

Dataset credit: LegalUp IPC to BNS section finder (CC BY 4.0); Devendra Parihar, Indian Penal Code (IPC) Sections Information (Kaggle, metadata lists Apache 2.0). See license_verification.json. Government texts are kept here for private verification.
