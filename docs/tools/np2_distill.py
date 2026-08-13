"""Print ranked top-N candidates per concept from an np2_search_results_*.json.
Usage: python np2_distill.py <results.json> [topn]"""
import json
import sys

data = json.load(open(sys.argv[1]))
topn = int(sys.argv[2]) if len(sys.argv) > 2 else 3
print(f"MODEL {data['model']}  LAYER {data['layer']}")
missing = []
for concept, blob in data["concepts"].items():
    ranked = blob.get("ranked", [])
    n_fail = sum(1 for q, r in blob.get("raw", {}).items() if not r)
    flag = f"  ({n_fail} queries empty/failed)" if n_fail else ""
    print(f"\n== {concept}{flag}")
    if not ranked:
        missing.append(concept)
        print("   -- NO CANDIDATES --")
    for r in ranked[:topn]:
        print(f"   {r['index']:>7}  cos={r['cos']:.3f}  {r['description'][:90]}")
if missing:
    print(f"\nMISSING CONCEPTS: {missing}")
