from pathlib import Path
import json
import re
import shutil

root = Path(__file__).parent
build = root / 'clean_build'
source = Path(r'C:/Users/hp/Downloads/IPC-BNS-SMARTCOM2027-Final-Delivery/proofs-code-results/base_main_before_author.tex')
results = json.loads((root / 'ipc_bns_results.json').read_text())
ablation = json.loads((root / 'phase_recheck_results.json').read_text())
text = source.read_text()

text = text.replace('Citation-Aware Retrieval and Privacy-Constrained Routing for the IPC--BNS Transition',
                    'Exact-Subsection Retrieval for the IPC--BNS Transition with Citation Checking')
text = text.replace('Citation retrieval and disclosure control', 'Exact-subsection retrieval and citation checking')
text = text.replace('An IPC citation can lead', 'An Indian Penal Code (IPC) citation can lead')
text = text.replace('a related BNS topic', 'a related Bharatiya Nyaya Sanhita (BNS) topic')
text = text.replace('423 eligible offense descriptions', '423 crosswalk-matched rows')
text = text.replace('On offense text, MiniLM and BGE reached Recall@1 of 0.634 and 0.631, respectively.',
                    'On offense text, MiniLM and Dense BGE reached Recall@1 of 0.657 and 0.650, respectively.')
text = text.replace('key-only lookup reached 0.993 while a five-fold verified key--heading guard reached 0.837 with 0.156 abstention',
                    'key-only lookup reached 1.000 while a five-fold verified key--heading guard reached 0.894 with 0.106 abstention')
text = text.replace('Both regex and prototype embedding gates achieved F1 of 1.000 on these templated scenarios and each generated 30 actual local loopback posts with zero confidential posts; two altered-consent controls were rejected.', 'Both detectors achieved F1 of 1.000 on held-out templates. At a fixed threshold of 0.75, the identifier check marked 40 of 60 confidential scenarios for external dispatch.')
text = text.replace('These results support precise keyed lookup but do not establish legal-source correctness or deployment privacy.',
                    'These results describe crosswalk agreement and show the limits of identifier-based routing.')
text = text.replace('The Bharatiya Nyaya Sanhita (Act 45 of 2023) establishes the statutory text,',
                    'The Bharatiya Nyaya Sanhita (Act 45 of 2023) took effect on 1 July 2024 and establishes the statutory text,')
text = text.replace('BM25F-labeled method', 'score-blended BM25 method')
text = text.replace('BM25F', 'score-blended BM25')
text = text.replace('The evaluated gateway computes a regex or embedding-based confidentiality decision $A$',
                    'The evaluated gateway computes $A(q)\in\{0,1\}$, an identifier detector\'s allow decision. A value of one means no listed identifier was detected. This is not client authorization. The gateway also computes')
text = text.replace('low crosswalk similarity $L=[s<\\tau]$, and a freshness marker $F$.',
                    'low crosswalk similarity $L=[s<\\tau]$, and a freshness marker $F$.')
text = text.replace('Dispatch requires a valid grant and $A\\wedge(L\\vee F)$.',
                    'The local test dispatches when a test grant validates and $A(q)\\wedge(L\\vee F)$ holds.')
text = text.replace('A local HMAC-SHA256 grant', 'A local hash-based message authentication code (HMAC-SHA256) test grant')
text = text.replace('Reciprocal rank fusion uses', 'Reciprocal rank fusion (RRF) uses')
text = text.replace('matched inputs', 'matched inputs')
text = text.replace('Kaggle provided 423 eligible offense rows', 'Kaggle provided 423 crosswalk-matched rows')
text = text.replace('Five folds cluster Kaggle rows by IPC key.',
                    'Of 423 matched rows, 373 use the Offense field and 50 use the Description fallback because Offense is missing. No matched row was dropped. Five folds cluster Kaggle rows by IPC key.')
text = text.replace('Fig.~\\ref{fig:comparison}', 'Fig.~\\ref{fig:comparison}')

names = {'BM25':'BM25','BM25F':'score-blended BM25 (OOF)','Dense BGE':'BGE',
         'Hybrid RRF':'Hybrid RRF','Key Only':'Key only','Guarded Hybrid':'Syntax guard',
         'MiniLM':'MiniLM','Verified guarded hybrid':'Verified guard (OOF)'}
for track, label in [('offense_text_only','Offense-text-only track'),('citation_bearing','Citation-bearing track')]:
    start = text.index('\\caption{' + label)
    end = text.index('\\end{table}', start)
    block = text[start:end]
    for method, values in results['tracks'][track].items():
        printable = ['--' if values[key] is None else f'{values[key]:.3f}'
                     for key in ('r1','r3','r5','mrr','abstain','selective_accuracy')]
        row = names[method] + ' & ' + ' & '.join(printable) + r'\\'
        old_name = {'BM25F':'score-blended BM25','Dense BGE':'BGE','Key Only':'Key only',
                    'Guarded Hybrid':'Syntax guard','Verified guarded hybrid':'Verified guard (OOF)'}.get(method, method)
        block = re.sub(r'(?m)^' + re.escape(old_name) + r' & .*?\\\\$', lambda _: row, block)
    text = text[:start] + block + text[end:]

offense = results['paired_vs_bm25']['offense_text_only']['Dense BGE']
citation = results['paired_vs_bm25']['citation_bearing']['Verified guarded hybrid']
old_start = text.index('On offense text, MiniLM reached Recall@1')
old_end = text.index('\\begin{table}[tbp]\\caption{Deterministic stress suite', old_start)
new_results = (
    'On offense text, MiniLM reached Recall@1 0.657, Dense BGE 0.650, and BM25 0.615. '
    f'Dense BGE minus BM25 was {offense["delta_r1"]:+.3f}, with IPC-key-cluster 95\\% interval '
    f'[{offense["cluster_ci95"][0]:.3f}, {offense["cluster_ci95"][1]:.3f}] and Holm-adjusted '
    f'$p={offense["holm_adjusted_p"]:.3f}$. On citation-bearing text, key-only and Syntax guard '
    'both reached Recall@1 1.000 against the same crosswalk used to supply the keys. '
    f'Verified guard reached 0.894 with abstention 0.106. Its difference from BM25 was '
    f'{citation["delta_r1"]:+.3f}, cluster 95\\% interval '
    f'[{citation["cluster_ci95"][0]:.3f}, {citation["cluster_ci95"][1]:.3f}], and Holm-adjusted '
    f'$p={citation["holm_adjusted_p"]:.3f}$. Neither adjusted comparison reached $p<0.05$. '
    'Offense-track full-row weights were 0.0, 0.0, 0.0, 0.1, and 0.0 across folds. '
    'The citation-track fold weights are reported in the results archive.\n'
)
text = text[:old_start] + new_results + text[old_end:]
text = text.replace('All routing folds selected $\\tau=0.600$.','All routing folds selected $\\tau=0.300$, the first tied value in the grid.')
text = text.replace('At a fixed $\\tau=0.75$, the original regex rule instead marked 70 prohibited cases for external dispatch and 40 of 60 confidential cases.',
                    'At fixed $\\tau=0.75$, the identifier-only Syntax guard marked all 20 privileged and all 20 sealed queries, plus 30 public in-domain queries, for external dispatch. These are 70 false external decisions, including 40 of 60 confidential cases. This sweep recorded decisions only. The separate out-of-fold loopback test recorded HTTP POSTs.')
text = text.replace('The perfect held-out fixture score reflects template separability and does not establish real-world privacy.',
                    'The out-of-fold score reflects separation of these templates.')
text = text.replace('The out-of-fold score reflects separation of these templates.',
    'The out-of-fold score reflects separation of these templates. At $\\tau=0.75$, '
    'removing the identifier check also sends the 20 explicit-identifier cases. Removing low similarity '
    'blocks the 20 privileged, 20 sealed, and 30 public in-domain cases. Removing freshness changes '
    'no decision. All 30 public out-of-domain queries carry a freshness marker, while low similarity '
    'also selects them. The embedding detector was fitted on training-fold centroids and evaluated '
    'on held-out scenario templates.')
text = text.replace('The verified guard rejected 20 of 20 constructed conflicts but made 1 heading-only wrong mapping;',
                    'The verified guard rejected 20 of 20 constructed conflicts. The heading-only methods use different fallback logic: Syntax guard requires a unique exact heading match, whereas Verified guard ranks with BM25 and Dense BGE;')
text = text.replace('Both regex and embedding gates had OOF F1 1.000;', 'Both identifier and embedding gates had OOF F1 1.000;')
text = text.replace('Weak-retrieval fallback has been studied', 'Weak-retrieval fallback has been studied')
text = text.replace('The routing cases are synthetic and templated.', 'The routing cases are synthetic and templated. The identifier detector does not block confidential text without a listed identifier.')
text = text.replace('Citation-bearing key lookup remained strong at Recall@1 0.993; the verified consistency guard reached 0.837 with 0.156 abstention.',
                    'Citation-bearing key lookup reached Recall@1 1.000 against the indexed crosswalk; the verified consistency guard reached 0.894 with 0.106 abstention.')
text = text.replace('These measured outcomes support explicit citation checking and separate disclosure decisions, while legal-source accuracy and deployment privacy remain open validation tasks.',
                    'These measurements favor explicit citation checking. Legal-source accuracy and confidential text handling require independent validation.')
text = text.replace('\\subsection{Interpreting the matched retrieval tracks}', '\\subsection{Interpreting the matched retrieval tracks}')
text = text.replace('\\subsubsection*{Data availability and AI-use declaration.}', '\\subsubsection*{Data availability and AI-use declaration.}')
# The separate timing rerun records the common start-to-end boundary for each
# method over 40 citation-bearing queries after earlier model and index use.
timing = results.get('latency_end_to_end_ms', {}).get('citation_bearing', {})
if timing and all('median_ms' in values for values in timing.values()):
    start = text.index('\\begin{table}[tbp]\\caption{Measured milliseconds per citation-bearing query')
    end = text.index('\\end{table}', start) + len('\\end{table}')
    rows = []
    for method, label in names.items():
        values = timing[method]
        rows.append(f'{label} & {values["median_ms"]:.3f} & {values["mean_ms"]:.3f} & {values["p95_ms"]:.3f}\\\\')
    replacement = ('\\begin{table}[tbp]\\caption{Common-boundary end-to-end latency in milliseconds '
                   'after warm-up, three repeats of 40 citation-bearing queries. Model loading and index '
                   'construction are excluded.}\\label{tab:lat}\\centering\\scriptsize\n'
                   '\\begin{tabular}{lrrr}\\toprule Method & Median & Mean & p95\\\\\\midrule\n'
                   + '\n'.join(rows) + '\n\\bottomrule\\end{tabular}\\end{table}')
    text = text[:start] + replacement + text[end:]
    note_start = text.index('Table~\\ref{tab:lat} separates ranking time')
    note_end = text.index('\\section{Discussion and Limitations}', note_start)
    text = text[:note_start] + ('Table~\\ref{tab:lat} reports complete local query execution on the same '
             'timing boundary for each method. The timing sample contains 40 citation-bearing queries '
             'repeated three times. Model loading, index construction and loopback transport were outside '
             'the timed region.\n\n') + text[note_end:]
(build / 'main.tex').write_text(text)
print('wrote', build / 'main.tex')


