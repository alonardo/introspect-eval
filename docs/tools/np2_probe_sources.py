"""Probe candidate (model, source) combos via the keyless feature API.
Valid combos return feature JSON; also dump SAE-mapping metadata for registry cross-check."""
import json, time, urllib.request, urllib.error

COMBOS = [
    ("llama3.1-8b-it", ["19-resid-post-aa", "15-resid-post-aa", "23-resid-post-aa",
                        "19-resid-post-gf", "50-resid-post-gf"]),
    ("qwen2.5-7b-it",  ["19-resid-post-aa", "15-resid-post-aa", "23-resid-post-aa",
                        "20-matryoshka-65k", "20-matryoshka-chat-65k"]),
    ("gemma-3-12b-it", ["24-gemmascope-2-res-16k", "31-gemmascope-2-res-16k",
                        "12-gemmascope-2-res-16k", "41-gemmascope-2-res-16k"]),
]

META_KEYS = ["modelId", "layer", "sourceSetName", "hookName"]

def fetch(model, source, idx=0):
    url = f"https://www.neuronpedia.org/api/feature/{model}/{source}/{idx}"
    req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read().decode("utf-8", "replace")
            if body.strip().startswith("{"):
                return json.loads(body)
            return {"_nonjson": body[:120]}
    except urllib.error.HTTPError as e:
        return {"_http": e.code}
    except Exception as e:
        return {"_err": str(e)}

out = {}
for model, sources in COMBOS:
    print(f"\n### {model}")
    out[model] = {}
    for s in sources:
        d = fetch(model, s)
        if d and "index" in d:
            meta = {k: d.get(k) for k in META_KEYS if k in d}
            src = d.get("source") or {}
            sae = {k: src.get(k) for k in ("saelensRelease", "saelensSaeId", "saelensConfig",
                                            "hfRepoId", "hfFolderId", "type", "num_prompts",
                                            "notes") if src.get(k) is not None}
            n_expl = len(d.get("explanations", []) or [])
            print(f"  OK   {s}   meta={meta}  n_expl={n_expl}")
            if sae:
                print(f"       sae-mapping: {json.dumps(sae)[:400]}")
            out[model][s] = {"ok": True, "meta": meta, "sae": sae}
        else:
            print(f"  FAIL {s}   {d}")
            out[model][s] = {"ok": False, "resp": d}
        time.sleep(0.4)

with open("np2_probe_sources.json", "w") as f:
    json.dump(out, f, indent=1)
print("\nDONE")
