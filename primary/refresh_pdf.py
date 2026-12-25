from pathlib import Path
import json,re,shutil

root=Path(__file__).parent
paper=Path(r'C:/Users/hp/Downloads/IPC-BNS-SMARTCOM2027-Final-Delivery/paper')
out=root/'paper_revised'
shutil.copytree(paper,out,dirs_exist_ok=True)
d=json.loads((root/'ipc_bns_results.json').read_text())
names={'BM25':'BM25','BM25F':'BM25F (OOF)','Dense BGE':'BGE','Hybrid RRF':'Hybrid RRF','Key Only':'Key only','Guarded Hybrid':'Syntax guard','MiniLM':'MiniLM','Verified guarded hybrid':'Verified guard (OOF)'}
s=(out/'main.tex').read_text()
for track,label in [('offense_text_only','Offense-text-only track'),('citation_bearing','Citation-bearing track')]:
    start=s.index('\\caption{'+label)
    end=s.index('\\end{table}',start)
    block=s[start:end]
    for method,v in d['tracks'][track].items():
        vals=['--' if v[k] is None else f'{v[k]:.3f}' for k in ('r1','r3','r5','mrr','abstain','selective_accuracy')]
        row=names[method]+' & '+' & '.join(vals)+r'\\'
        block=re.sub(r'(?m)^'+re.escape(names[method])+r' & .*?\\\\$',lambda _:row,block)
    s=s[:start]+block+s[end:]
old='In terms of offense text, MiniLM and BGE achieved Recall@1 of 0.634 and 0.631, respectively. With citation-containing text, the key-only lookup attained 0.993 whereas the fivefold validated key-heading guard had 0.837 recall with 0.156 abstention.'
new='In terms of offense text, MiniLM and BGE achieved Recall@1 of 0.657 and 0.650, respectively. With citation-containing text, the key-only lookup attained 1.000 whereas the fivefold validated key-heading guard had 0.894 recall with 0.106 abstention.'
assert old in s;s=s.replace(old,new)
s=s.replace('423 eligible offense descriptions','423 matched offense descriptions').replace('423 external offenses','423 matched offenses')
s=s.replace('All routing folds were using $\\tau$ = 0.600.','All routing folds were using $\\tau$ = 0.300.')
s=s.replace('In offense text, MiniLM obtained Recall@1 0.634, BGE 0.631, and BM25 0.598.','In offense text, MiniLM obtained Recall@1 0.657, BGE 0.650, and BM25 0.615.')
s=s.replace('On citation-containing text, held-out BM25F chose the weight 1.000 in all folds and obtained Recall@1 0.908, equal to BM25. Verificd guard worked with threshold 0.750 for each of five folds and obtained Recall@1 0.837 with abstention 0.156 and selectivity 0.992. Key-only and Syntax guards both scored 0.993.','On citation-containing text, held-out BM25F obtained Recall@1 0.835. Verified guard obtained Recall@1 0.894 with abstention 0.106. Key-only and Syntax guards both scored 1.000.')
s=s.replace('423 crosswalk-key matches','423 crosswalk-key matches')
s=s.replace('Kaggle IPC dataset results in 423 eligible offense rows having at least one key in the crosswalk.','Kaggle IPC dataset yields 423 crosswalk-key matches. Of these, 373 use the Offense field and 50 use Description because Offense is recorded as missing. All 423 are evaluated.')
s=s.replace('Kaggle IPC dataset results in 423 eligible offense rows having at least one key in the crosswalk.','Kaggle IPC dataset yields 423 crosswalk-key matches. Of these, 373 use Offense and 50 use Description because Offense is missing. All 423 are evaluated.')
(out/'main.tex').write_text(s)
(out/'IPC_BNS_SMARTCOM2027_Final.tex').write_text(s)
shutil.copy2(root/'ipc_bns_results.json',out/'ipc_bns_results.json')
shutil.copy2(Path(r'C:/Users/hp/Downloads/IPC-BNS-SMARTCOM2027-Final-Delivery/proofs-code-results/plot_results.py'),out/'plot_results.py')
print(out)

