from pathlib import Path
import json,re,pymupdf
root=Path(__file__).parent
src=(root/'clean_build/main.tex').read_text(encoding='utf-8')
all423=json.loads((root/'ipc_bns_results.json').read_text())
only373=json.loads((root/'ipc_bns_results_373.json').read_text())
route=json.loads((root/'phase_recheck_results.json').read_text())
p=pymupdf.open(root/'clean_build/main.pdf')
text='\n'.join(x.get_text() for x in p)
assert len(p)==12,len(p)
fill=max(b[3] for b in p[-1].get_text('blocks'))/p[-1].rect.height
assert fill>=.75,fill
assert 'TODO' not in text and '-0.071' not in text
assert '0.057' in text and '0.056' in text and '0.571' in text
assert 'IPC 334' in text and 'IPC 456' in text
assert '0.678' in text and '0.716' in text and '0.949' in text
assert len(re.findall(r'\\bibitem\{',src))==20
for name in ['Retrieval and citation verification','Identifier-based dispatch diagnostic','Crosswalk and matched inputs','Tuning, uncertainty and execution','Stress and routing labels','Interpreting the matched retrieval tracks','Statistical and timing interpretation']:
 assert name in src,name
for track,method,printed in [('offense_text_only','BM25','0.615'),('offense_text_only','Dense BGE','0.650'),('citation_bearing','BM25','0.837'),('citation_bearing','Verified guarded hybrid','0.894')]:
 assert f'{all423["tracks"][track][method]["r1"]:.3f}'==printed
assert f'{only373["tracks"]["offense_text_only"]["BM25"]["r1"]:.3f}'=='0.678'
print(json.dumps({'pages':len(p),'last_page_fill':round(fill,3),'references':20,'status':'PASS'},indent=2))
