import csv,re,json,numpy as np,torch
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer,AutoModel
cross=list(csv.DictReader(open('data/concord.csv',encoding='utf-8-sig')))
toks=lambda s:re.findall(r'[a-z0-9]+',s.lower())
bm=BM25Okapi([toks(r['IPC section']+' '+r['Subject']+' '+r['BNS section']) for r in cross])
tok=AutoTokenizer.from_pretrained('BAAI/bge-small-en-v1.5',local_files_only=True)
model=AutoModel.from_pretrained('BAAI/bge-small-en-v1.5',local_files_only=True).eval();torch.set_num_threads(8)
def emb(texts):
 out=[]
 with torch.no_grad():
  for i in range(0,len(texts),32):
   inp=tok(texts[i:i+32],padding=True,truncation=True,max_length=256,return_tensors='pt')
   a=model(**inp).last_hidden_state[:,0,:].numpy().astype('float32');a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12);out.append(a)
 return np.concatenate(out)
v=emb([r['Subject'] for r in cross]); records=[]
for idx in (345,483):
 r=cross[idx];q=r['Subject'];b=np.argsort(-bm.get_scores(toks(q)),kind='stable');d=np.argsort(-(v@emb([q])[0]),kind='stable');scores=np.zeros(len(cross));scores[b]+=1/(60+np.arange(1,len(cross)+1));scores[d]+=1/(60+np.arange(1,len(cross)+1));j=int(np.argmax(scores));records.append({'probe_row':idx,'ipc':r['IPC section'],'heading':q,'gold':r['BNS section'],'rule':'abstain','verified_top_row':j,'verified_bns':cross[j]['BNS section'],'verified_correct':cross[j]['BNS section']==r['BNS section']})
open('heading_probe_trace.json','w').write(json.dumps(records,indent=2))
print(json.dumps(records,indent=2))
