"""Discover exact Neuronpedia source ids for target models (keyless API)."""
import json, re, time, urllib.request

MODELS = ["llama3.1-8b-it", "qwen2.5-7b-it", "gemma-3-12b-it"]

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            err = e
            time.sleep(2 * (attempt + 1))
    print(f"  ERROR {url}: {err}")
    return None

for m in MODELS:
    print(f"\n########## {m} ##########")
    # try API endpoint first
    txt = get(f"https://www.neuronpedia.org/api/model/{m}")
    if txt and txt.strip().startswith("{"):
        try:
            d = json.loads(txt)
            print("  [api/model OK] keys:", list(d.keys()))
            print(json.dumps(d, indent=1)[:3000])
            continue
        except Exception:
            pass
    # fallback: parse the model HTML page for source-id-looking strings
    txt = get(f"https://www.neuronpedia.org/{m}") or ""
    ids = sorted(set(re.findall(r'"((?:\d+-)?[a-z0-9]+(?:-[a-z0-9]+)*)"', txt)))
    # keep plausible SAE source ids
    keep = [i for i in ids if re.match(r"^\d+-", i) and len(i) > 4]
    print("  [html fallback] candidate source ids:")
    for k in keep:
        print("   ", k)
