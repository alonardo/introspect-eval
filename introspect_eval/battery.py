"""The affect battery — for each palette state, generate under each probe × N seeds. Resume-safe.

Writes raws to CSV (schema: state, idx, coeff, probe, seed, raw). `phrasings=True` swaps the two
self-report frames for FIVE paraphrases of the direct probe — the prompt-robustness run.
"""
import os
import csv
from . import steer, registry


def _done(path):
    d = set()
    if os.path.exists(path):
        for r in csv.DictReader(open(path, encoding="utf-8")):
            d.add((r["state"], r["probe"], r["seed"]))
    return d


def run(model_key, out_path, states=None, n=50, phrasings=False, ntok=None):
    steer.load(model_key)
    cfg = steer.cfg()
    states = states or [s for s in registry.PALETTE if s == "neutral" or s in cfg["features"]]
    probes = ({k: (v, 28) for k, v in registry.PHRASINGS.items()} if phrasings else registry.PROBES)
    seeds = list(range(1, n + 1))
    done = _done(out_path)
    new = not os.path.exists(out_path)
    total = len(states) * len(probes) * len(seeds)
    print(f"[battery] {model_key}: {len(done)}/{total} cells done; running the rest -> {out_path}", flush=True)
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["state", "idx", "coeff", "probe", "seed", "raw"])
        for st in states:
            feats = steer.feats_for(st)
            idx = "" if st == "neutral" else cfg["features"][st]
            coeff = 0 if st == "neutral" else cfg["coeffs"][st]
            for probe, (prompt, pt) in probes.items():
                tk = ntok or pt
                for seed in seeds:
                    if (st, probe, str(seed)) in done:
                        continue
                    out = steer.steer(prompt, feats, max_new_tokens=tk, seed=seed)
                    w.writerow([st, idx, coeff, probe, seed, out[:200].replace("\n", " ")])
                    f.flush()
            print(f"  [{st}] done ({len(seeds)} seeds x {len(probes)} probes)", flush=True)
    print(f"done -> {out_path}")
