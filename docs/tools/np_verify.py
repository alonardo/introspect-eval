import json, time, urllib.request

MODEL = "gemma-2-9b-it"
LAYER = "20-gemmascope-res-16k"

FEATURES = [12748, 15719, 126, 13623, 9871, 12076, 2755, 557, 11271, 16170, 4965,
            1883, 3170, 951, 2389, 3283, 8730, 12864, 4621, 13488, 2666, 6430,
            15277, 5966, 12964, 15472]

def fetch(idx):
    url = f"https://www.neuronpedia.org/api/feature/{MODEL}/{LAYER}/{idx}"
    req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except Exception as e:
            err = e
            time.sleep(2 * (attempt + 1))
    print(f"ERROR fetching {idx}: {err}")
    return None

def clean(t):
    return t.replace("▁", " ").replace("\n", "\\n")

for idx in FEATURES:
    d = fetch(idx)
    if not d:
        continue
    print(f"\n##### FEATURE {idx} #####")
    exps = d.get("explanations", [])
    for e in exps:
        print(f"  EXPL [{e.get('explanationModelName','?')}/{e.get('typeName','?')}]: {e.get('description','')!r}")
    pos = d.get("pos_str", [])[:8]
    print(f"  TOP+LOGITS: {[clean(p) for p in pos]}")
    print(f"  density frac_nonzero: {d.get('frac_nonzero')}")
    acts = d.get("activations", []) or []
    acts = sorted(acts, key=lambda a: -(a.get("maxValue") or 0))[:3]
    for a in acts:
        toks = a.get("tokens", [])
        vals = a.get("values", [])
        mi = a.get("maxValueTokenIndex", 0) or 0
        lo, hi = max(0, mi - 10), min(len(toks), mi + 8)
        snippet = ""
        for i in range(lo, hi):
            t = clean(toks[i])
            if i == mi:
                snippet += f"[[{t}]]"
            else:
                snippet += t
        print(f"  ACT max={a.get('maxValue'):.1f}: ...{snippet}...")
    time.sleep(0.3)
print("\nDONE")
