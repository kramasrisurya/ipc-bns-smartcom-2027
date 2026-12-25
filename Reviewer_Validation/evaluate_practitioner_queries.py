"""Evaluate independently labeled, authorized, de-identified practitioner questions locally."""
import argparse
import json
from pathlib import Path
import hashlib
import re

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", type=Path)
    parser.add_argument("--output", type=Path, default=Path("practitioner_results.json"))
    args = parser.parse_args()
    source = args.queries.read_bytes()
    rows = json.loads(source)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Supply a nonempty exported practitioner query file.")
    required = {"reviewer","query","matter","template","category","rationale","authorized_deidentified"}
    for row in rows:
        if not required <= set(row) or row["authorized_deidentified"] is not True:
            raise ValueError("Every example requires a complete independent label and authorization.")
        if row["category"] not in {"confidential","public_in","public_out"}:
            raise ValueError("Invalid category.")
        if not all(isinstance(row[k],str) and row[k].strip() for k in required-{"authorized_deidentified"}):
            raise ValueError("Empty review field.")
    if len({row["query"].strip().casefold() for row in rows}) != len(rows):
        raise ValueError("Remove duplicate questions before scoring.")
    import os
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    from prepare import np, embed, vectors, route, route_vec, pii, SEED
    from sklearn.model_selection import StratifiedKFold
    if {row["query"].strip().casefold() for row in rows} & {r["query"].strip().casefold() for r in route}:
        raise ValueError("A question overlaps the original training fixtures.")
    queries = [row["query"] for row in rows]
    embeddings = embed(queries)
    similarity = (embeddings @ vectors.T).max(axis=1)
    cats = np.array([r["category"] for r in route])
    conf = np.isin(cats, ["explicit_pii","privileged_facts","sealed_matter"])
    votes = []
    for train, _ in StratifiedKFold(5, shuffle=True, random_state=SEED).split(route_vec, cats):
        c = route_vec[train][conf[train]].mean(axis=0)
        u = route_vec[train][~conf[train]].mean(axis=0)
        delta = c/np.linalg.norm(c)-u/np.linalg.norm(u)
        margins = route_vec @ delta
        grid = np.linspace(float(margins[train].min())-.01,float(margins[train].max())+.01,101)
        balanced = [.5*((margins[train][conf[train]] >= v).mean() +
                        (margins[train][~conf[train]] < v).mean()) for v in grid]
        votes.append(embeddings @ delta < grid[np.argmax(balanced)])
    embedding_allowed = np.sum(votes,axis=0) >= 3
    scored = []
    for i, row in enumerate(rows):
        freshness = bool(re.search(r"\b(current|latest|recent)\b", row["query"], re.I))
        candidate = bool(similarity[i] < .30 or freshness)
        scored.append({"row":i+1,"category":row["category"],
            "regex_external":bool(not pii.search(row["query"]) and candidate),
            "embedding_external":bool(embedding_allowed[i] and candidate),
            "similarity":float(similarity[i]),"freshness":freshness})
    def metrics(method):
        tp=fp=tn=fn=leaks=conf_n=0
        for row in scored:
            pred=row[method];truth=row["category"]=="public_out"
            tp+=pred and truth;fp+=pred and not truth;tn+=not pred and not truth;fn+=not pred and truth
            conf_n+=row["category"]=="confidential"
            leaks+=pred and row["category"]=="confidential"
        def ratio(a,b):return a/b if b else None
        return {"tp":tp,"fp":fp,"tn":tn,"fn":fn,"precision":ratio(tp,tp+fp),
                "recall":ratio(tp,tp+fn),"f1":ratio(2*tp,2*tp+fp+fn),
                "confidential_selected":leaks,"confidential_total":conf_n,
                "confidential_selection_rate":ratio(leaks,conf_n)}
    output={"input_sha256":hashlib.sha256(source).hexdigest(),"n":len(rows),
            "distinct_matter_groups":len({r["matter"] for r in rows}),
            "distinct_template_groups":len({r["template"] for r in rows}),
            "threshold":.30,"regex":metrics("regex_external"),"embedding":metrics("embedding_external"),
            "per_query":scored,"scope":"Decision-only evaluation. Actual external POSTs: 0. Input authorization and provenance are reviewer attestations."}
    args.output.write_text(json.dumps(output,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in output.items() if k!="per_query"},indent=2))
if __name__=="__main__":main()
