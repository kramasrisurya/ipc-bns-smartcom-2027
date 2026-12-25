"""Evaluate independently authored IPC/BNS citation challenges.
Input CSV columns: query,gold_bns,case_type. Authors must supply and verify rows.
The CSV should include correct, absent, wrong, and near-miss citations such as
318(1) versus 318(4), with gold_bns checked against India Code.
"""
import argparse,csv,json,re
from collections import Counter
from pathlib import Path

def normalize(s): return re.sub(r'\s+','',s).upper()
def evaluate(rows,crosswalk):
 bykey={}
 for r in crosswalk: bykey.setdefault(normalize(r['IPC section']),set()).add(normalize(r['BNS section']))
 outcomes=[]
 for row in rows:
  q=row['query'];gold=normalize(row['gold_bns'])
  matches=re.findall(r'\bIPC\s*(?:section|sec\.?|s\.?)\s*(\d+[A-Za-z]{0,2})\b',q,re.I)
  pred=bykey.get(normalize(matches[0])) if len(matches)==1 else None
  status='abstain' if not pred else ('correct' if gold in pred else 'wrong')
  outcomes.append({'case_type':row['case_type'],'query':q,'gold_bns':gold,'predicted_bns':sorted(pred) if pred else [],'status':status})
 counts=Counter(x['status'] for x in outcomes)
 return {'n':len(outcomes),'counts':dict(counts),'per_case':outcomes}
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('queries_csv');ap.add_argument('--crosswalk',default='data/concord.csv');ap.add_argument('--output',default='human_query_results.json');a=ap.parse_args()
 with open(a.queries_csv,encoding='utf-8-sig',newline='') as f:queries=list(csv.DictReader(f))
 with open(a.crosswalk,encoding='utf-8-sig',newline='') as f:cross=list(csv.DictReader(f))
 required={'query','gold_bns','case_type'}
 if not queries or any(not required.issubset(r) or not r['query'].strip() or not r['gold_bns'].strip() for r in queries):raise ValueError('Human-verified query, gold_bns and case_type required for every row')
 result=evaluate(queries,cross)
 Path(a.output).write_text(json.dumps(result,indent=2),encoding='utf-8')
 print(json.dumps({'n':result['n'],'counts':result['counts']},indent=2))
