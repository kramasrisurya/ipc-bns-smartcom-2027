import json,re
from pathlib import Path
import pymupdf
base=Path(__file__).parent
s=(base/'clean_build/main.tex').read_text(encoding='utf-8')
r=json.loads((base/'ipc_bns_results.json').read_text())
r373=json.loads((base/'ipc_bns_results_373.json').read_text())
timing=json.loads((base/'timing_key_guard.json').read_text())
mapnames={'BM25':'BM25','score-blended BM25 (OOF)':'BM25F','BGE':'Dense BGE','Hybrid RRF':'Hybrid RRF','Key only':'Key Only','Syntax guard':'Guarded Hybrid','MiniLM':'MiniLM','Verified guard (OOF)':'Verified guarded hybrid'}
assert len(mapnames)==8
for track,label,nextlabel in [('offense_text_only','tab:offense_text_only','tab:citation_bearing'),('citation_bearing','tab:citation_bearing','fig:comparison')]:
 section=s[s.index('\\label{'+label+'}'):s.index('\\label{'+nextlabel+'}')]
 for printed,method in mapnames.items():
  row=next(x for x in section.splitlines() if x.startswith(printed+' &'))
  nums=[float(x.strip().rstrip('\\')) for x in row.split('&')[1:6]]
  data=r['tracks'][track][method]
  assert nums==[round(data[x],3) for x in ('r1','r3','r5','mrr','abstain')],(track,method,nums)
# Stress Table 3 is the verified guard data, not the exact-heading rule.
sec=s[s.index('\\label{tab:stress}'):s.index('\\label{fig:routing}')]
for label,key in [('Clean citation','clean'),('Format variation','format'),('Citation typo','typos'),('Heading only','offense'),('Conflicting fields','conflict')]:
 row=next(x for x in sec.splitlines() if x.startswith(label+' &'))
 values=[float(x.strip().rstrip('\\')) for x in row.split('&')[1:]]
 d=r['cross_validation']['verified_guard']['stress'][key]
 assert values[1:]==[d['exact_mapping_accuracy'],d['wrong_mapping_rate'],d['safe_abstention_rate']]
assert 'cross_validation' in (base/'clean_build/plot_results.py').read_text()
assert '0.00061' in s and '0.00062' in s
assert round(timing['Key only']['mean_ms'],5)==.00061
assert round(timing['Syntax guard']['mean_ms'],5)==.00062
assert '0.678' in s and round(r373['tracks']['offense_text_only']['BM25']['r1'],3)==.678
assert '0.75 in each of five folds' in s
pdf=pymupdf.open(base/'clean_build/main.pdf')
assert len(pdf)==12
alltext='\n'.join(p.get_text() for p in pdf)
refs=alltext[alltext.index('References'):]
body=alltext[:alltext.index('References')]
nums=[int(x) for x in re.findall(r'\[(\d+)\]',body)]
assert nums==list(range(1,21)),nums
assert len(re.findall(r'\\bibitem\{',s))==20
assert all(f'Fig. {i}.' in alltext for i in (1,2,3))
print(json.dumps({'status':'PASS','page_count':len(pdf),'citation_order':nums,'table_rows_checked':16,'stress_slices_checked':5,'figure_data':'verified source selected'},indent=2))
