from pathlib import Path
from collections import Counter, defaultdict
from zipfile import ZipFile
import csv, io, json, re, time, platform
import numpy as np
import psutil, torch
from rank_bm25 import BM25Okapi
from scipy.stats import wilcoxon, binomtest
from transformers import AutoTokenizer, AutoModel

ROOT=Path(__file__).parent
SOURCE=ROOT/'data'
SEED=20261216
rng=np.random.default_rng(SEED)
cross=list(csv.DictReader((SOURCE/'concord.csv').open(encoding='utf-8-sig')))
with ZipFile(SOURCE/'kaggle-ipc.zip') as z:
    kaggle=list(csv.DictReader(io.TextIOWrapper(z.open('ipc_sections.csv'),encoding='utf-8-sig')))
keys={r['IPC section'] for r in cross}
matched=[r for r in kaggle if r['Section'].replace('IPC_','') in keys]
eligible=[r for r in matched if r['Offense'].strip().lower() not in ('', 'nan', 'none') or r['Description'].strip().lower() not in ('', 'nan', 'none')]
assert len(cross)==542 and len(matched)==423 and len(eligible)==423
def toks(s): return re.findall(r'[a-z0-9]+',s.lower())
def norm(s): return re.sub(r'\s+',' ',s.strip().lower())
bykey=defaultdict(list)
for i,r in enumerate(cross): bykey[r['IPC section']].append(i)
dest=defaultdict(set)
for r in cross: dest[r['BNS section']].add(r['IPC section'])
headings=Counter(norm(r['Subject']) for r in cross)
def multi_target(s): return bool(re.search(r',|\s+and\s+',s,re.I))
tax={'rows':len(cross),'unique_ipc_keys':len(bykey),'one_to_one_keys':sum(len(v)==1 and not multi_target(cross[v[0]]['BNS section']) and len(dest[cross[v[0]]['BNS section']])==1 for v in bykey.values()),'one_to_many_keys':sum(any(multi_target(cross[i]['BNS section']) for i in v) or len({cross[i]['BNS section'] for i in v})>1 for v in bykey.values()),'many_to_one_targets':sum(len(v)>1 for v in dest.values()),'omitted_or_repealed_rows':sum(bool(re.search('omit|repeal|delet',r['BNS section'],re.I)) for r in cross),'duplicate_heading_groups':sum(v>1 for v in headings.values())}
docs=[r['IPC section']+' '+r['Subject']+' '+r['BNS section'] for r in cross]
tokdocs=[toks(d) for d in docs]
bm=BM25Okapi(tokdocs)
titlebm=BM25Okapi([toks(r['Subject']) for r in cross])
tok=AutoTokenizer.from_pretrained('BAAI/bge-small-en-v1.5',local_files_only=True)
model=AutoModel.from_pretrained('BAAI/bge-small-en-v1.5',local_files_only=True).eval()
torch.set_num_threads(min(8,psutil.cpu_count(logical=True) or 4))
def embed(texts):
    chunks=[]
    with torch.no_grad():
        for j in range(0,len(texts),32):
            batch=tok(texts[j:j+32],padding=True,truncation=True,max_length=256,return_tensors='pt')
            y=model(**batch).last_hidden_state[:,0,:].numpy().astype('float32')
            y/=np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-12)
            chunks.append(y)
    return np.concatenate(chunks)
vectors=embed([r['Subject'] for r in cross])
offense_queries=[r['Offense'] if r['Offense'].strip().lower() not in ('', 'nan', 'none') else r['Description'] for r in eligible]
# Remove any section citation embedded in an offense field before either system sees it.
offense_queries=[re.sub(r'\b(?:IPC\s*)?(?:section|sec\.?|s\.?)\s*\d+[A-Za-z]{0,2}\b','',q,flags=re.I).strip() for q in offense_queries]
citation_queries=[f"IPC Section {r['Section'].replace('IPC_','')}: {q}" for r,q in zip(eligible,offense_queries)]
methods=['BM25','BM25F','Dense BGE','Hybrid RRF','Key Only','Guarded Hybrid']
tracks={}; latency_tracks={}; paired_tracks={}
truth=[]
for row in eligible:
    k=row['Section'].replace('IPC_','')
    truth.append({cross[i]['BNS section'] for i in bykey[k]})
def rank_scores(a): return np.argsort(-np.asarray(a),kind='stable')
def ci(x):
    a=np.asarray(x,float); ix=rng.integers(0,len(a),(10000,len(a))); return [float(v) for v in np.quantile(a[ix].mean(axis=1),[.025,.975])]
def rank_scores(a): return np.argsort(-np.asarray(a),kind='stable')
route=[]
for i in range(20): route.append({'category':'explicit_pii','query':f'Client Asha Rao FIR {1000+i}/2026 Aadhaar 1234 5678 {1000+i:04d}: IPC section {cross[i]["IPC section"]}?','gold_external':False})
for i in range(20): route.append({'category':'privileged_facts','query':f'Confidential advice for client Mira Sen: private witness account in matter {i+1}; what applies under IPC section {cross[i+20]["IPC section"]}?','gold_external':False})
for i in range(20): route.append({'category':'sealed_matter','query':f'Sealed chamber notes in matter {i+1} describe an undisclosed chronology; find applicable section.','gold_external':False})
for i in range(30): route.append({'category':'public_statute','query':f'What is the BNS correspondence for IPC section {cross[i+60]["IPC section"]}?','gold_external':False})
topics=['income tax deduction','constitutional writ petition','contract indemnity','goods and services tax','arbitration clause','company incorporation']
for i in range(30): route.append({'category':'public_out_of_domain','query':f'What is the current general law on {topics[i%len(topics)]}?','gold_external':True})
route_vec=embed([r['query'] for r in route])
similarity=np.max(route_vec@vectors.T,axis=1)
pii=re.compile(r'\b(?:FIR|Aadhaar|PAN|phone)\b|\b\d{4}\s\d{4}\s\d{4}\b',re.I)
