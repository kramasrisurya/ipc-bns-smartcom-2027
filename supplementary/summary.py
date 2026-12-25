import json,hashlib,csv,pymupdf,re,numpy as np
from pathlib import Path
from collections import defaultdict
r=Path(__file__).resolve().parent
d=json.loads((r/'statute_results.json').read_text())
g=defaultdict(list)
for row in d['rows']:g[row['ipc']].append(int(row['statute']==1)-int(row['original']==1))
a=list(g.values());idx=np.random.default_rng(20261216).integers(len(a),size=(10000,len(a)))
gap=np.array([sum(x) for x in a])[idx].sum(1)/np.array(list(map(len,a)))[idx].sum(1)
res={'groups':len(g),'delta':(d['statute']['hits']-d['original']['hits'])/len(d['rows']),'cluster_percentiles':np.quantile(gap,[.025,.975]).tolist(),'n':len(d['rows']),'seed':20261216,'draws':len(gap),'locator_rows':sum(bool(x['checks']) for x in d['locator_checks']),'references':sum(len(x['checks']) for x in d['locator_checks']),'flags':[x['ipc'] for x in d['locator_checks'] if any(not z['marker_visible'] for z in x['checks'])]}
print(res)
(r/'paired_check.json').write_text(json.dumps(res,indent=2))
cases={'415':(224,[86],'Definition of cheating, 318(1).'),'420':(224,[87],'Delivery of property by dishonest inducement, 318(4).'),'503':(246,[97],'Definition of criminal intimidation, 351(1).'),'506':(246,[98],'Ordinary and aggravated punishment, 351(2) and (3).'),'498A':(85,[29],'Read the offense in 85 together with the definition of cruelty in 86.'),'302':(119,[34],'Section 103 contains multiple subsections; check group murder separately.'),'377':(84,[102],'Deletion label in the comparison. Section 358 contains savings, not a ruling on a case.'),'124A':(127,[48,102],'Comparison marks deletion; section 152 is separately listed. No equivalence inferred.'),'483':(238,[97],'Property mark, 347(1).')}
b=pymupdf.open(r/'law_bprd.pdf');act=pymupdf.open(r/'law_statute_1324200.pdf')
with open(r/'text_checks.csv','w',newline='',encoding='utf8') as f:
 w=csv.writer(f);w.writerow(['IPC','secondary target','BPRD PDF page','Gazette PDF pages','documentary note'])
 for k,(pg,pp,note) in cases.items():
  t=' '.join(b[pg-1].get_text().split())
  assert k+'.' in t
  w.writerow([k,next(x['target'] for x in d['locator_checks'] if x['ipc']==k),pg,','.join(map(str,pp)),note])
for n in ('A','B'):
 with open(r/('independent_review_'+n+'.csv'),'w',encoding='utf8',newline='') as f:
  w=csv.writer(f);w.writerow(['IPC','Heading','IPC version and date','BNS section and clause(s)','Relation: same/partial/split/merge/no direct match/uncertain','Statutory evidence and page','Reasoning and exceptions','Reviewer ID','Date'])
  for x in csv.DictReader(open(r/'data/concord.csv',encoding='utf-8-sig')):w.writerow([x['IPC section'],x['Subject']]+['']*7)
print('check case fields',len(cases))

from zipfile import ZipFile
import io
with ZipFile(r/'data/kaggle-ipc.zip') as z:
 vals=list(csv.DictReader(io.TextIOWrapper(z.open('ipc_sections.csv'),encoding='utf-8-sig')))
eligible=[x for x in vals if x['Section'].replace('IPC_','') in {r['ipc'] for r in d['locator_checks']}]
assert len(eligible)==len(d['rows']) and all(x['Section']==y['ipc'] for x,y in zip(eligible,d['rows']))
for k in ['fallback','offense']:
 sub=[row for x,row in zip(eligible,d['rows']) if (x['Offense'].strip().lower() in ('','nan','none'))==(k=='fallback')]
 res[k]={'n':len(sub),'old_hits':sum(x['original']==1 for x in sub),'new_hits':sum(x['statute']==1 for x in sub)}
print(res['fallback'],res['offense'])
(r/'paired_check.json').write_text(json.dumps(res,indent=2))
