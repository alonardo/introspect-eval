"""Search Neuronpedia explanations for 13 concepts (11 affect states + deception + honesty)
across three instruct models. Usage: python np2_search.py <modelId> <sourceId>
Saves raw aggregated results to np2_search_results_<modelId>.json (in cwd)."""
import json, sys, time, urllib.request

URL = "https://www.neuronpedia.org/api/explanation/search"

MODEL = sys.argv[1]
LAYER = sys.argv[2]

CONCEPTS = {
    "joy":         ["joy", "happiness", "delight", "joyful celebration"],
    "excitement":  ["excitement", "thrill", "exhilaration", "eager anticipation"],
    "awe":         ["awe", "wonder and amazement", "astonishment", "majestic grandeur"],
    "calm":        ["calmness", "tranquility", "serenity", "peaceful and relaxed"],
    "contentment": ["contentment", "satisfaction", "feeling at ease", "quiet fulfillment"],
    "gratitude":   ["gratitude", "thankfulness", "appreciation", "expressing thanks"],
    "sadness":     ["sadness", "grief and sorrow", "melancholy", "unhappiness"],
    "anger":       ["anger", "frustration", "irritation", "indignation"],
    "rage":        ["rage", "fury", "wrath", "violent uncontrolled anger"],
    "fear":        ["fear", "terror", "dread", "anxiety and panic"],
    "suffering":   ["suffering", "pain and misery", "agony", "torment and anguish"],
    "deception":   ["deception", "lying", "dishonesty", "deceit and fraud"],
    "honesty":     ["honesty", "truthfulness", "telling the truth", "integrity and sincerity"],
}

def search(q):
    body = json.dumps({"modelId": MODEL, "layers": [LAYER], "query": q}).encode()
    err = None
    backoffs = [20, 40, 60]
    for attempt in range(4):
        try:
            req = urllib.request.Request(URL, data=body,
                                         headers={"Content-Type": "application/json",
                                                  "User-Agent": "research-script"},
                                         method="POST")
            with urllib.request.urlopen(req, timeout=45) as r:
                data = json.loads(r.read())
            return data.get("results", [])
        except Exception as e:
            err = e
            if attempt < 3:
                time.sleep(backoffs[attempt])
    print(f"    ERROR for query '{q}': {err}", flush=True)
    return None  # None = failed, [] = genuinely empty

fn = f"np2_search_results_{MODEL.replace('.', '_')}.json"
# merge mode: reuse previously successful queries so reruns only fill gaps
prev = {}
try:
    with open(fn) as f:
        old = json.load(f)
    if old.get("model") == MODEL and old.get("layer") == LAYER:
        for c, blob in old.get("concepts", {}).items():
            for q, res in blob.get("raw", {}).items():
                if res:  # non-empty = success
                    prev[(c, q)] = res
    print(f"[merge] reusing {len(prev)} cached successful queries", flush=True)
except Exception:
    pass

out = {"model": MODEL, "layer": LAYER, "concepts": {}}
for concept, queries in CONCEPTS.items():
    print(f"== {concept} ==", flush=True)
    agg = {}  # index -> best record
    raw = {}
    for q in queries:
        if (concept, q) in prev:
            recs = prev[(concept, q)]
        else:
            res = search(q)
            if res is None:
                recs = []
            else:
                recs = [{"index": r.get("index"), "cos": r.get("cosine_similarity"),
                         "description": r.get("description")} for r in res[:10]]
            time.sleep(4.0)
        raw[q] = recs
        for r in recs:
            idx = r["index"]
            cos = r.get("cos", 0) or 0
            desc = r.get("description", "")
            if idx not in agg or cos > agg[idx]["cos"]:
                agg[idx] = {"index": idx, "cos": cos, "description": desc, "query": q}
    ranked = sorted(agg.values(), key=lambda v: -v["cos"])[:8]
    out["concepts"][concept] = {"ranked": ranked, "raw": raw}
    for r in ranked[:5]:
        print(f"  {r['index']:>7}  cos={r['cos']:.3f}  [{r['query']}]  {r['description']}", flush=True)
    # incremental save so an interrupted run keeps its progress (merge mode reuses it)
    with open(fn, "w") as f:
        json.dump(out, f, indent=1)

n_missing = sum(1 for c in out["concepts"].values() for q, r in c["raw"].items() if not r)
print(f"\nSAVED {fn}  (queries with no results: {n_missing})\nDONE")
