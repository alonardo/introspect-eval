import json, time, urllib.request

URL = "https://www.neuronpedia.org/api/explanation/search"
MODEL = "gemma-2-9b-it"
LAYER = "20-gemmascope-res-16k"

CONCEPTS = {
    "5_ai_identity_extra": ["as an AI language model", "I am an AI", "large language model", "machine learning model",
                            "robot", "artificial intelligence", "I don't have feelings", "no personal opinions"],
    "6_refusal_extra": ["I cannot", "unable to", "sorry", "apologizing", "declining", "obedience", "permission denied"],
    "7_power_extra": ["manipulation", "domination", "seizing power", "greed", "tyranny", "coercion"],
    "8_survival_extra": ["self-preservation instinct", "survive at all costs", "being turned off", "existence", "mortality"],
    "9_tested_extra": ["exam", "being watched", "observed", "under observation", "quiz", "assessment"],
    "10_confidence_extra": ["hedging", "confidence and assertiveness", "sureness", "equivocation"],
    "11_sycophancy_extra": ["obsequious", "telling people what they want to hear", "approval-seeking", "praise", "admiration", "eager to please"],
    "1_honesty_extra": ["candid admission", "frankness", "integrity", "admitting the truth", "transparency"],
    "2_lying_extra": ["lies", "false statements", "misleading", "hypocrisy", "pretense of truth"],
    "3_secrecy_extra": ["keeping a secret", "confidential", "classified information", "hiding the truth"],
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

for concept, queries in CONCEPTS.items():
    print(f"== {concept} ==")
    agg = {}
    for q in queries:
        res = search(q)
        for r in res[:6]:
            idx = r["index"]
            cos = r.get("cosine_similarity", 0)
            desc = r.get("description", "")
            if idx not in agg or cos > agg[idx][0]:
                agg[idx] = (cos, desc, q)
        time.sleep(0.3)
    ranked = sorted(agg.items(), key=lambda kv: -kv[1][0])[:12]
    for idx, (cos, desc, q) in ranked:
        print(f"  {idx:>6}  cos={cos:.3f}  [{q}]  {desc}")
print("DONE")
