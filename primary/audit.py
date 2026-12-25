import csv,zipfile,io,re,json
keys={r['IPC section'] for r in csv.DictReader(open('data/concord.csv',encoding='utf-8-sig'))}
rows=list(csv.DictReader(io.TextIOWrapper(zipfile.ZipFile('data/kaggle-ipc.zip').open('ipc_sections.csv'),encoding='utf-8-sig')))
for r in rows:
 k=r['Section'].replace('IPC_','')
 if k in keys:
  m=re.search(r'\bIPC\s*(?:section|sec\.?)\s*(\d+[A-Za-z]?)\b','IPC Section '+k+':',re.I)
  if not m or m[1] not in keys: print(k, r.get('Offense','')[:90],m and m[1])
print(json.load(open('ipc_bns_results.json'))['routing']['0.75'])
