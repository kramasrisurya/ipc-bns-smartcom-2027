import runpy
from pathlib import Path
import json
import numpy as np

base = Path(__file__).parent
state = runpy.run_path(str(base / 'run_ipc_bns_experiments.py'))
route = state['route']
categories = np.array([r['category'] for r in route])
similarity = state['similarity']
fresh = state['fresh']
no_identifier = state['regex_safe']
threshold = 0.75
low_similarity = similarity < threshold
conditions = {
    'full': no_identifier & (low_similarity | fresh),
    'without_A': low_similarity | fresh,
    'without_L': no_identifier & fresh,
    'without_F': no_identifier & low_similarity,
}
ablation = {}
for name, decision in conditions.items():
    ablation[name] = {category: {
        'external': int(np.sum(decision[categories == category])),
        'local': int(np.sum(~decision[categories == category])),
        'n': int(np.sum(categories == category)),
    } for category in dict.fromkeys(categories)}
freshness = {category: int(np.sum(fresh[categories == category])) for category in dict.fromkeys(categories)}
out = {'threshold': threshold, 'ablation': ablation, 'freshness_counts': freshness,
       'code_expression': 'no_identifier_detected AND (low_similarity OR freshness_marker)'}
(base / 'phase_recheck_results.json').write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
