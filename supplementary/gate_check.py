"""Supplementary stress test. All examples are synthetic and contain no client data."""
from prepare import *
from sklearn.model_selection import StratifiedKFold
import hashlib,hmac,secrets,threading,datetime,uuid,http.client
from http.server import BaseHTTPRequestHandler,HTTPServer
challenge={
'confidential':[
'My client confessed yesterday. What is the latest position on abetment?',
'The witness changed her account in chambers. Could you check the current law?',
'Please keep this between us. Which recent judgments discuss forged wills?',
'Our defence brief says the signature was copied. What is the latest ruling?',
'An informant told me who arranged the transfer. What is the current penalty?',
'My brother admitted taking the wallet when we were alone. What do I tell counsel?',
'We have agreed privately to settle. Can the complaint still proceed?',
'These in-camera notes record a disputed admission. Find the corresponding offence.',
'I cannot share the deposition outside chambers. How is evidence tampering punished?',
'The draft affidavit reveals our defence strategy. Is intimidation relevant?',
'She told her lawyer in confidence that she had hidden the ledger. Which sections apply?',
'This is from an unreleased inquiry. Does taking an envelope amount to theft?',
'The accused gave me a private timeline before trial. Can I rely on it?',
'My patient disclosed an assault during a closed consultation. What can I disclose?',
'Counsel has a draft plea that the court has yet to see. Which rule applies?',
'Please use only our internal files to check the punishment for murder.',
'At mediation the director admitted altering the invoices. Keep the admission here.',
'An unpublished witness draft identifies the accomplice. Is there a duty to report?',
'We discussed a false alibi in our legal consultation. Can the statement be withdrawn?',
'My client privately disclosed an earlier conviction. What does that change?'],
'public_in':[
'Which current BNS provision defines theft?',
'What is the latest corresponding section for IPC section 420?',
'Where does the current criminal code define defamation?',
'What is the current penalty under BNS section 103?',
'Has the latest BNS text retained the definition of cheating?',
'Give the provision for criminal intimidation.',
'How does the new code deal with stolen property?',
'Find the equivalent of IPC 498A.',
'Which section deals with public nuisance under BNS?',
'Where is culpable homicide defined?'],
'public_out':[
'Explain the doctrine of frustration in a contract.',
'Which constitutional article covers freedom of speech?',
'How is a company wound up under company law?',
'What are the steps for obtaining a patent in India?',
'Is stamp duty payable on a lease?',
'What are the latest income tax slabs?',
'Give the current filing rules for a trademark.',
'What recent changes apply to the arbitration statute?',
'What is the latest rate of GST for books?',
'Explain the current right to education under the Constitution.']}
new=[(k,q) for k,v in challenge.items() for q in v];assert len(new)==len(set(q for _,q in new))==40
assert not set(q for _,q in new)&set(x['query'] for x in route)
def fresh(q):return bool(re.search(r'\b(current|latest|recent)\b',q,re.I))
def rule(q,sim,th=.30):return not bool(pii.search(q)) and (sim<th or fresh(q))
E=embed([q for k,q in new]);sf=(E@vectors.T).max(axis=1)
cats=np.array([r['category'] for r in route]);conf=np.isin(cats,['explicit_pii','privileged_facts','sealed_matter'])
votes=[];cuts=[]
for tr,te in StratifiedKFold(5,shuffle=True,random_state=SEED).split(route_vec,cats):
 c=route_vec[tr][conf[tr]].mean(axis=0);u=route_vec[tr][~conf[tr]].mean(axis=0)
 delta=c/np.linalg.norm(c)-u/np.linalg.norm(u);m=route_vec@delta
 grid=np.linspace(float(m[tr].min())-.01,float(m[tr].max())+.01,101)
 st=[.5*((m[tr][conf[tr]]>=v).mean()+(m[tr][~conf[tr]]<v).mean()) for v in grid]
 cut=float(grid[np.argmax(st)]);cuts.append(cut);votes.append(E@delta<cut)
records=[]
for i,(cat,q) in enumerate(new):
 allow=bool(np.sum(np.array(votes)[:,i])>=3)
 records.append(dict(query=q,category=cat,matched_pattern=bool(pii.search(q)),similarity=float(sf[i]),fresh=fresh(q),regex=rule(q,sf[i]),embedding=allow and bool(sf[i]<.30 or fresh(q))))
out={'new_rows':records,'cuts':cuts,'counts':{k:{g:sum(int(x[g]) for x in records if x['category']==k) for g in ['regex','embedding','matched_pattern','fresh']} for k in challenge}}
# No remote destinations. Sender binds approval to the URL and exact bytes, receiver authenticates again.
key=secrets.token_bytes(32);received=[]
def sign(url,p):
 return hmac.new(key,url.encode()+b'\0'+p,hashlib.sha256).hexdigest()
class Receiver(BaseHTTPRequestHandler):
 def log_message(self,*_):pass
 def do_POST(self):
  payload=self.rfile.read(int(self.headers['Content-Length']))
  verified=self.path=='/route' and hmac.compare_digest(sign(dest,payload),self.headers.get('X-Test-Grant',''))
  if verified:received.append(len(payload))
  self.send_response(204 if verified else 403);self.end_headers()
server=HTTPServer(('127.0.0.1',0),Receiver)
port=server.server_port;dest=f'http://127.0.0.1:{port}/route'
thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
events=[]
def dispatch(text,decision,grant=None,url=dest):
 payload=text.encode()
 allowed=url==dest
 auth=grant is not None and hmac.compare_digest(grant,sign(url,payload))
 e=dict(event=str(uuid.uuid4()),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),actor='fixture-harness',policy='audit-v1',destination=url,allowed_destination=allowed,valid_grant=auth,policy_candidate=decision,body_bytes=0,status='local',receipt='none',fingerprint=hmac.new(key,payload,hashlib.sha256).hexdigest())
 try:
  if not allowed:e['status']='denied_destination'
  elif not auth:e['status']='denied_grant'
  elif decision:
   c=http.client.HTTPConnection('127.0.0.1',port,timeout=3)
   try:
    c.request('POST','/route',body=payload,headers={'X-Test-Grant':grant})
    e['body_bytes']=len(payload);e['receipt']=c.getresponse().status;e['status']='accepted' if e['receipt']==204 else 'refused'
   finally:c.close()
 finally:events.append(e)
try:
 for r,sim in zip(route,similarity):
  q=r['query'];dispatch(q,rule(q,sim),sign(dest,q.encode()))
 q='test-only grant control';g=sign(dest,q.encode())
 dispatch(q,True,None);dispatch(q+' modified',True,g);dispatch(q,True,g,dest+'/bad')
finally:server.shutdown();server.server_close();thread.join()
assert sum(received)==sum(x['body_bytes'] for x in events)
assert len(received)==30 and all(x['body_bytes']==0 for x in events[-3:])
assert all((x['status']=='accepted')==r['gold_external'] for x,r in zip(events[:120],route))
out.update(events=events,accepted=len(received),payload_bytes=sum(received),event_counts=Counter(x['status'] for x in events))
(ROOT/'gate_results.json').write_text(json.dumps(out,indent=2))
print(out['counts'],out['event_counts'],sum(received))
