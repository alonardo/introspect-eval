"""Verify Neuronpedia feature labels against top logits + max-activating examples.
Usage: python np2_verify.py <modelId> <sourceId> <idx1> <idx2> ...
   or: python np2_verify.py --spec np2_verify_spec.json   (spec: {model, layer, features:{concept: idx}})
Prints evidence and saves trimmed raw JSON to np2_verify_<modelId>.json."""
import json, sys, time, urllib.request, urllib.error

def fetch(model, layer, idx):
    url = f"https://www.neuronpedia.org/api/feature/{model}/{layer}/{idx}"
    err = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.loads(r.read())
        except Exception as e:
            err = e
            time.sleep(min(4 * (2 ** attempt), 45))
    print(f"ERROR fetching {idx}: {err}", flush=True)
    return None

def clean(t):
    return t.replace("▁", " ").replace("\n", "\\n")

def trim(d, n_acts=6):
    acts = sorted(d.get("activations") or [], key=lambda a: -(a.get("maxValue") or 0))[:n_acts]
    return {
        "index": d.get("index"),
        "explanations": [{"model": e.get("explanationModelName"), "type": e.get("typeName"),
                          "description": e.get("description")} for e in (d.get("explanations") or [])],
        "pos_str": (d.get("pos_str") or [])[:10],
        "neg_str": (d.get("neg_str") or [])[:5],
        "frac_nonzero": d.get("frac_nonzero"),
        "activations": [{"maxValue": a.get("maxValue"),
                         "maxValueTokenIndex": a.get("maxValueTokenIndex"),
                         "tokens": a.get("tokens"), "values": a.get("values")} for a in acts],
    }

def show(concept, d):
    idx = d.get("index")
    print(f"\n##### {concept or ''} FEATURE {idx} #####", flush=True)
    for e in d.get("explanations", []) or []:
        print(f"  EXPL [{e.get('explanationModelName','?')}/{e.get('typeName','?')}]: {e.get('description','')!r}")
    print(f"  TOP+LOGITS: {[clean(p) for p in (d.get('pos_str') or [])[:10]]}")
    print(f"  density frac_nonzero: {d.get('frac_nonzero')}")
    acts = sorted(d.get("activations") or [], key=lambda a: -(a.get("maxValue") or 0))[:4]
    for a in acts:
        toks = a.get("tokens") or []
        mi = a.get("maxValueTokenIndex", 0) or 0
        lo, hi = max(0, mi - 12), min(len(toks), mi + 8)
        snippet = "".join(f"[[{clean(toks[i])}]]" if i == mi else clean(toks[i]) for i in range(lo, hi))
        mv = a.get("maxValue") or 0
        print(f"  ACT max={mv:.1f}: ...{snippet}...", flush=True)

if sys.argv[1] == "--spec":
    spec = json.load(open(sys.argv[2]))
    model, layer = spec["model"], spec["layer"]
    items = list(spec["features"].items())  # (concept, idx)
else:
    model, layer = sys.argv[1], sys.argv[2]
    items = [(None, int(i)) for i in sys.argv[3:]]

out = {"model": model, "layer": layer, "features": {}}
for concept, idx in items:
    d = fetch(model, layer, idx)
    if not d:
        out["features"][str(idx)] = {"concept": concept, "error": "fetch failed"}
        continue
    show(concept, d)
    rec = trim(d)
    rec["concept"] = concept
    out["features"][str(idx)] = rec
    time.sleep(1.0)

fn = f"np2_verify_{model.replace('.', '_')}.json"
with open(fn, "w") as f:
    json.dump(out, f, indent=1)
print(f"\nSAVED {fn}\nDONE")
