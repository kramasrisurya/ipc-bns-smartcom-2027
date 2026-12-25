from pathlib import Path
import re,unicodedata,csv,json,difflib,collections
from pylatexenc.latex2text import LatexNodes2Text
r=Path(r'C:\Users\hp\Downloads\IPC_BNS_Final_Package');s=(r/'paper'/'main.tex').read_text(encoding='utf-8');author=(r/'author_supplied_text.txt').read_text(encoding='utf-8')
def norm(t):return re.sub(r'[^a-z0-9]+',' ',unicodedata.normalize('NFKD',t).lower()).strip()
def sentences(t):
 t=re.sub(r'\s+',' ',t).strip();t=re.sub(r'\b(Fig|Dr|Eq)\.',lambda m:m[0].replace('.','<DOT>'),t)
 return [x.replace('<DOT>','.').strip() for x in re.split(r'(?<=[.!?])\s+(?=[A-Z])',t) if x.strip()]
ac=sentences(author);an=[norm(x) for x in ac];full=norm(author)
body=s[s.index(r'\begin{abstract}'):s.index(r'\begin{thebibliography}')]
captions=re.findall(r'\\caption\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}',body)
for env in ('figure','table','algorithm'):body=re.sub(r'\\begin\{'+env+r'\}.*?\\end\{'+env+r'\}','\n',body,flags=re.S)
body=re.sub(r'\\(?:cite|label|keywords|section|subsection|subsubsection|renewcommand|setlength)\*?\{[^}]*\}(?:\{[^}]*\})?','',body)
body=re.sub(r'\\ref\{([^}]+)\}',lambda m:{'alg:guard':'1','alg:route':'2'}.get(m[1],''),body)
body=LatexNodes2Text().latex_to_text(body)
rows=[]
for kind,text in [('prose',x) for x in sentences(body)]+[('caption',LatexNodes2Text().latex_to_text(x)) for x in captions]:
 n=norm(text)
 if not n:continue
 scores=[difflib.SequenceMatcher(None,n,x).ratio() for x in an];best=max(range(len(scores)),key=scores.__getitem__)
 if n in full:status='USER-SUPPLIED WORDING MATCH';reason='Matches supplied file after punctuation and LaTeX normalization.'
 elif scores[best]>=.45:status='ASSISTANT-EDITED / MIXED';reason='Related to user wording but not a verbatim match; includes technical corrections.'
 else:status='RETAINED OR ASSISTANT-ADDED';reason='No close supplied-text match; retained protocol or connecting wording. Original authorship cannot be inferred from style.'
 rows.append({'id':f'S{len(rows)+1:03}','kind':kind,'status':status,'sentence':text,'nearest_user_passage':ac[best],'similarity':round(scores[best],3),'note':reason})
with (r/'sentence_provenance.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
counts=collections.Counter(x['status'] for x in rows)
lines=['# Sentence-level provenance checklist','This records wording provenance, not human/AI authorship detection. The user-supplied file itself contains earlier assistant text, so a match does not prove original human authorship. Math/citations are normalized for comparison. Reference metadata, table values, headings and algorithm pseudocode are structured material, not humanized prose.','The 13 correction passages were edited by the assistant for technical precision. The main supplied text is preserved in author_supplied_text.txt.','',str(dict(counts)),'']
for x in rows:lines += [f"## {x['id']} — {x['status']}",x['sentence'],'',x['note'],'']
(r/'SENTENCE_PROVENANCE.md').write_text('\n'.join(lines),encoding='utf-8')
print(dict(counts))
