from pathlib import Path
import csv,io,json,re,time,platform
from zipfile import ZipFile
from collections import defaultdict
import numpy as np,psutil,torch,transformers,sklearn,scipy,matplotlib
base=Path(__file__).parent
cross=list(csv.DictReader(open(base/'data/concord.csv',encoding='utf-8-sig')))
with ZipFile(base/'data/kaggle-ipc.zip') as z:kaggle=list(csv.DictReader(io.TextIOWrapper(z.open('ipc_sections.csv'),encoding='utf-8-sig')))
keys={r['IPC section'] for r in cross};eligible=[r for r in kaggle if r['Section'].replace('IPC_','') in keys]
queries=[f"IPC Section {r['Section'].replace('IPC_','')}: "+(r['Offense'] if r['Offense'].strip().lower() not in ('','nan','none') else r['Description']) for r in eligible[:40]]
bykey=defaultdict(list)
for i,r in enumerate(cross):bykey[r['IPC section']].append(i)
pat=re.compile(r'\bIPC\s*(?:section|sec\.?)\s*(\d+[A-Za-z]{0,2})\b',re.I)
def key_only(q):
 m=pat.search(q);key=m.group(1) if m else None
 return bykey.get(key,[])
def syntax_guard(q):
 m=pat.search(q);key=m.group(1) if m else None
 rows=bykey.get(key,[])
 if rows:return rows
 raise AssertionError('all timed citation-bearing inputs must have a valid key')
# Both timed functions parse the same input and return an actual row list.
for q in queries:assert key_only(q)==syntax_guard(q)
for _ in range(100):
 for q in queries:key_only(q);syntax_guard(q)
samples={k:[] for k in ('Key only','Syntax guard')}
for rep in range(500):
 for j,q in enumerate(queries):
  methods=[('Key only',key_only),('Syntax guard',syntax_guard)] if (rep+j)%2 else [('Syntax guard',syntax_guard),('Key only',key_only)]
  for name,func in methods:
   t=time.perf_counter_ns();func(q);samples[name].append((time.perf_counter_ns()-t)/1e6)
summary={k:{'median_ms':float(np.median(v)),'mean_ms':float(np.mean(v)),'p95_ms':float(np.quantile(v,.95)),'n_calls':len(v)} for k,v in samples.items()}
summary['boundary']='same citation-bearing input, regex parse, keyed-row list returned; warm-up 100x40; alternating order; 500x40 timed calls per method';summary['hardware']={'cpu':platform.processor(),'logical_cpus':psutil.cpu_count(),'ram_bytes':psutil.virtual_memory().total,'os':platform.platform(),'gpu_used':False,'versions':{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,'transformers':transformers.__version__,'scikit_learn':sklearn.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__}}
(base/'timing_key_guard.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
