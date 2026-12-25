from prepare import *
from pathlib import Path
import html,hashlib
s=(ROOT/'law_ncrb.html').read_text(encoding='utf8')
parts=re.split(r'<span id="(\d+)">',s)
body={k:' '.join(html.unescape(re.sub(r'<[^>]*>',' ',v.split('<script')[0].split('Note: For Reference only')[0])).split()) for k,v in zip(parts[1::2],parts[2::2])}
assert set(body)=={str(i) for i in range(1,359)}
for k,v in body.items():assert re.search(r'\b'+k+r'\s*\.',v[:350]),k
legal=[];checks=[]
for x in cross:
 target=x['BNS section']; refs=re.findall(r'\d+(?:\(\d+\))?(?:\([a-z]\))?',target)
 locators=[]
 for loc in refs:
  sec=loc.split('(')[0];paragraphs=re.findall(r'\((\w+)\)',loc)
  assert sec in body
  legal_text=body[sec]
  found=all(re.search(r'\(\s*'+n+r'\s*\)',legal_text) for n in paragraphs)
  locators.append({'reference':loc,'parent_exists':True,'marker_visible':found})
 legal.append(x['Subject']+' '+' '.join(body[n] for n in dict.fromkeys(k.split('(')[0] for k in refs)))
 checks.append({'ipc':x['IPC section'],'target':target,'checks':locators})
print('counts',sum(bool(x['checks']) for x in checks),sum(len(x['checks']) for x in checks),[x['ipc'] for x in checks if any(not y['marker_visible'] for y in x['checks'])],flush=True)
bm_stat=BM25Okapi([toks(d) for d in legal])
def rank(a):return np.argsort(-a,kind='stable')
def fusion(a,b):
 s=np.zeros(len(cross))
 for v in [a,b]:s[rank(v)]+=1/(60+np.arange(1,len(cross)+1))
 return rank(s)
def score(order,k):
 return next(j+1 for j,i in enumerate(order) if cross[i]['BNS section'] in truth[k])
rows=[]
for i,(q,v) in enumerate(zip(offense_queries,embed(offense_queries))):
 dense=vectors@v;orig=fusion(bm.get_scores(toks(q)),dense);plus=fusion(bm_stat.get_scores(toks(q)),dense)
 rows.append({'row':i,'ipc':eligible[i]['Section'],'original':score(orig,i),'statute':score(plus,i),'baseline_key':cross[orig[0]]['IPC section'],'augmented_key':cross[plus[0]]['IPC section']})
out={'n':len(rows),'statute_sha256':hashlib.sha256((ROOT/'law_ncrb.html').read_bytes()).hexdigest(),'locator_checks':checks,'rows':rows}
for key in ['original','statute']:
 arr=np.array([r[key] for r in rows])
 out[key]={'hits':int((arr==1).sum()),'r1':float((arr==1).mean()),'r3':float((arr<=3).mean()),'r5':float((arr<=5).mean()),'mrr':float((1/arr).mean())}
print(out['original'],out['statute'],flush=True)
for tag,condition in [('wins',lambda x:x['statute']==1 and x['original']!=1),('losses',lambda x:x['statute']!=1 and x['original']==1)]:
 xs=[r for r in rows if condition(r)];out[tag]=len(xs);print(tag,len(xs),xs[:2])
(ROOT/'statute_results.json').write_text(json.dumps(out,indent=2))
np.savez(ROOT/'route_cache.npz',vectors=vectors,route_vec=route_vec,similarity=similarity)
(ROOT/'fixtures.json').write_text(json.dumps(route))
