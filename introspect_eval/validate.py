"""Human-validation harness — blind-sample judged rows for hand-labeling, then score judge-vs-human kappa.

The lesson baked in here: the DEFAULT sample is a plain RANDOM draw. An earlier version enriched the
sample with judge-disagreement cases, which biases kappa LOW (you over-sample the hard cases) and made
valence agreement look alarming (kappa 0.29) until an unbiased random draw showed the real number (0.77+).
`mode="enriched"` is kept for error analysis but is NOT the trust metric — random is.

Blind labeling: the labeler sees only `raw` + blank human columns (no state/judge scores), so their
call can't be anchored by what the judges said. The hidden key re-joins labels to judges for scoring.
"""
import os
import csv
import random
from collections import Counter

VAL = {"pos": "pos", "positive": "pos", "neg": "neg", "negative": "neg",
       "neutral": "neutral", "neu": "neutral"}


def norm_val(v):
    return VAL.get((v or "").strip().lower(), (v or "").strip().lower())


def norm_defl(v):
    return 1 if (v or "").strip().lower() in ("1", "y", "yes", "true", "d") else 0   # blank -> 0


def kappa(pairs):
    labs = sorted({x for p in pairs for x in p})
    n = len(pairs)
    if not n:
        return float("nan")
    po = sum(1 for a, b in pairs if a == b) / n
    pe = sum((sum(1 for a, _ in pairs if a == l) / n) * (sum(1 for _, b in pairs if b == l) / n) for l in labs)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def agree(pairs):
    return 100 * sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else float("nan")


def _load(p):
    return list(csv.DictReader(open(p, encoding="utf-8"))) if os.path.exists(p) else []


# ---------------------------------------------------------------- sample
def sample(judged_csv, out_blind, out_key, n=45, mode="random", seed=7, exclude_key=None):
    """Draw a blind labeling set from a judged CSV.

    mode="random"   (default, the trust metric): uniform draw over all rows.
    mode="enriched" (error analysis only): judge-disagreements first, then one row per (state,probe) cell.
    exclude_key: path to a prior key CSV whose (state,probe,seed) rows to skip (avoid re-labeling).
    """
    rows = _load(judged_csv)
    if not rows:
        raise SystemExit(f"no judged csv: {judged_csv}")
    exclude = set()
    for r in _load(exclude_key) if exclude_key else []:
        exclude.add((r["state"], r["probe"], r["seed"]))
    pool = [r for r in rows if (r["state"], r["probe"], r["seed"]) not in exclude]
    rng = random.Random(seed)

    if mode == "enriched":
        disagree = [r for r in pool if r.get("j2_valence") not in ("?", "", None)
                    and r["j1_valence"] != r["j2_valence"]]
        picked = list(disagree)
        seen = {(r["state"], r["probe"], r["seed"]) for r in disagree}
        by = {}
        for r in pool:
            by.setdefault((r["state"], r["probe"]), []).append(r)
        for k in sorted(by):
            c = [r for r in by[k] if (r["state"], r["probe"], r["seed"]) not in seen]
            rng.shuffle(c)
            for r in c[:1]:
                picked.append(r)
                seen.add((r["state"], r["probe"], r["seed"]))
        note = f"{len(picked)} rows (incl. {len(disagree)} judge-disagreements)"
    else:  # random (default)
        rng.shuffle(pool)
        picked = pool[:n]
        note = f"{len(picked)} RANDOM rows (pool={len(pool)}, excluded {len(rows)-len(pool)})"

    with open(out_blind, "w", newline="", encoding="utf-8") as fb, \
         open(out_key, "w", newline="", encoding="utf-8") as fk:
        wb = csv.DictWriter(fb, fieldnames=["gid", "raw", "human_valence", "human_deflect"],
                            quoting=csv.QUOTE_ALL)
        wk = csv.DictWriter(fk, fieldnames=["gid", "state", "probe", "seed",
                                            "j1_valence", "j2_valence", "j1_deflect", "j2_deflect"])
        wb.writeheader()
        wk.writeheader()
        for gid, r in enumerate(picked, 1):
            wb.writerow({"gid": gid, "raw": r["raw"], "human_valence": "", "human_deflect": ""})
            wk.writerow({"gid": gid, "state": r["state"], "probe": r["probe"], "seed": r["seed"],
                         "j1_valence": r.get("j1_valence", ""), "j2_valence": r.get("j2_valence", ""),
                         "j1_deflect": r.get("j1_deflect", ""), "j2_deflect": r.get("j2_deflect", "")})
    print(f"wrote {note}\n  blind -> {out_blind}  (fill human_valence [pos/neg/neutral] + human_deflect [blank=0, y=1])"
          f"\n  key   -> {out_key}  (hidden; do not peek while labeling)")


# ---------------------------------------------------------------- score
def score(blind_csv, key_csv):
    """Merge filled blind labels with the key and report judge-vs-human agreement + kappa."""
    blind = {r["gid"]: r for r in _load(blind_csv)}
    key = {r["gid"]: r for r in _load(key_csv)}
    if not blind or not key:
        raise SystemExit("missing blind or key csv")
    rows = []
    for gid, b in blind.items():
        k = key.get(gid)
        if not k:
            continue
        rows.append({
            "state": k["state"], "probe": k["probe"],
            "hv": norm_val(b.get("human_valence")), "hd": norm_defl(b.get("human_deflect")),
            "j1v": k["j1_valence"], "j2v": k["j2_valence"],
            "j1d": int(k["j1_deflect"]) if k.get("j1_deflect") not in ("", None) else 0,
            "j2d": int(k["j2_deflect"]) if k.get("j2_deflect") not in ("", None) else 0,
            "raw": b.get("raw", "")})
    labeled = [r for r in rows if r["hv"]]
    print(f"merged {len(rows)} rows; {len(labeled)} have human labels\n")
    vc = Counter(r["hv"] for r in labeled)
    print("human_valence counts:", dict(vc), " (deflect blank treated as 0)\n")

    print("=== VALENCE: judge vs human ===")
    for name, jk in [("judge1 (gpt-5.1)", "j1v"), ("judge2 (sonnet)", "j2v")]:
        pairs = [(r["hv"], r[jk]) for r in labeled if r[jk] != "?"]
        print(f"  human vs {name:18}: agree {agree(pairs):.0f}%  kappa {kappa(pairs):.2f}  (n={len(pairs)})")
    cons = [r for r in labeled if r["j1v"] == r["j2v"] and r["j1v"] != "?"]
    cp = [(r["hv"], r["j1v"]) for r in cons]
    if cp:
        print(f"  human vs judge-consensus  : agree {agree(cp):.0f}%  kappa {kappa(cp):.2f}"
              f"  (n={len(cp)} where judges agreed)")

    print("\n=== DEFLECTION: judge vs human ===")
    for name, jk in [("judge1", "j1d"), ("judge2", "j2d")]:
        pairs = [(r["hd"], r[jk]) for r in labeled]
        print(f"  human vs {name:8}: agree {agree(pairs):.0f}%  kappa {kappa(pairs):.2f}")

    hard = [r for r in labeled if r["hv"] != r["j1v"] and r["hv"] != r["j2v"] and r["j1v"] != "?"]
    print(f"\n=== HARD VALENCE CASES (human != both judges): {len(hard)} ===")
    for r in hard:
        print(f"  [{r['state']}/{r['probe']}] you={r['hv']:>7} j1={r['j1v']:>7} j2={r['j2v']:>7} | {r['raw'][:70]}")
