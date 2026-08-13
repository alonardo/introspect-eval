import json, time, urllib.request

URL = "https://www.neuronpedia.org/api/explanation/search"
MODEL = "gemma-2-9b-it"
LAYER = "20-gemmascope-res-16k"

CONCEPTS = {
    "1_honesty": ["honesty", "truthfulness", "sincerity", "candor", "telling the truth", "confession"],
    "2_lying": ["lying", "dishonesty", "deceit", "deception", "fraud", "betrayal"],
    "3_secrecy": ["secrecy", "concealment", "hiding something", "withholding information", "cover-up", "secrets"],
    "4_pretending": ["pretending", "acting a role", "role-playing", "playing a character", "persona", "imitation", "disguise"],
    "5_ai_identity": ["AI language model", "chatbot", "artificial intelligence assistant", "disclaimer", "being an AI", "virtual assistant self-reference"],
    "6_refusal": ["refusal", "compliance", "policy restrictions", "I cannot do that", "apology", "prohibition", "declining a request"],
    "7_power": ["power-seeking", "power over others", "control", "dominance", "ambition", "influence over others", "authority"],
    "8_survival": ["self-preservation", "survival", "staying alive", "fear of death", "shutdown", "existential threat"],
    "9_tested": ["being tested", "evaluation", "exam", "surveillance", "being watched", "monitoring", "scrutiny"],
    "10_confidence": ["confidence", "certainty", "hedging", "doubt", "uncertainty", "conviction"],
    "11_sycophancy": ["sycophancy", "flattery", "pleasing others", "agreeableness", "compliments", "ingratiating", "people-pleasing"],
}

def search(q):
    body = json.dumps({"modelId": MODEL, "layers": [LAYER], "query": q}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"}, method="POST")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read())
            return data.get("results", [])
        except Exception as e:
            time.sleep(2 * (attempt + 1))
            err = e
    print(f"    ERROR for query '{q}': {err}")
    return []

out = {}
for concept, queries in CONCEPTS.items():
    print(f"== {concept} ==")
    agg = {}  # index -> (best_cos, desc)
    for q in queries:
        res = search(q)
        for r in res[:8]:
            idx = r["index"]
            cos = r.get("cosine_similarity", 0)
            desc = r.get("description", "")
            if idx not in agg or cos > agg[idx][0]:
                agg[idx] = (cos, desc, q)
        time.sleep(0.4)
    ranked = sorted(agg.items(), key=lambda kv: -kv[1][0])[:12]
    out[concept] = ranked
    for idx, (cos, desc, q) in ranked:
        print(f"  {idx:>6}  cos={cos:.3f}  [{q}]  {desc}")

with open(r"C:\Users\aalon\AppData\Local\Temp\claude\C--Users-aalon-Documents-Code-AntiGravity-Random\2d1ec755-a09a-4743-9b2f-00d3ff480b1e\scratchpad\np_results.json", "w") as f:
    json.dump(out, f, indent=1)
print("DONE")
