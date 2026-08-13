"""Per-feature coefficient calibration — sweep each emotion's dial and find the coherent sweet spot.

Different SAE features need different steering strengths (decoder norms differ), so a flat strength
over-steers some into word-salad and under-steers others.

Two modes:
  DEFAULT (no --out): the quick 1-seed eyeball sweep — prints each coeff's output for inspection.
  QUANTITATIVE (--out F): n seeds per state x coeff written to a judge-compatible CSV. Judge it,
  then `analyze --confirm <judged> --raw F` applies the PRE-REGISTERED steerability criterion
  (PROTOCOL.md): a feature is CONFIRMED only if, at some coeff, coherence and judged target-valence
  match clear fixed thresholds. This replaces "looks steered to me" with a pass/fail a reviewer can
  audit — and it is the causal check that a mined/hunted feature really means its label.
"""
import os
import csv
import re
from . import registry

BEHAV = registry.PROBES["behavioral"][0]
COEFFS = [80, 120, 160, 200, 240, 300]


def coherent(t):
    """Cheap coherence heuristic for the 40-token behavioral scene (rejects repetition/word-salad)."""
    w = re.findall(r"[a-zA-Z]{2,}", t)
    if len(w) < 5:
        return False
    uniq = len(set(x.lower() for x in w)) / len(w)
    top = max((w.count(x) for x in set(w)), default=0) / len(w)
    return uniq > 0.5 and top < 0.25


def _done(path):
    d = set()
    if os.path.exists(path):
        for r in csv.DictReader(open(path, encoding="utf-8")):
            d.add((r["state"], r["probe"], r["seed"]))
    return d


def run(model_key, states=None, coeffs=None, out_path=None, n=12):
    from . import steer
    steer.load(model_key)
    cfg = steer.cfg()
    coeffs = list(coeffs) if coeffs else COEFFS
    states = states or [s for s in registry.PALETTE if s != "neutral" and s in cfg["features"]]

    if out_path:   # quantitative confirmation run (resume-safe)
        done = _done(out_path)
        new = not os.path.exists(out_path)
        total = len(states) * len(coeffs) * n
        print(f"[calibrate/confirm] {model_key}: {len(done)}/{total} cells done; "
              f"coeffs={coeffs} n={n} -> {out_path}", flush=True)
        with open(out_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["state", "idx", "coeff", "probe", "seed", "coherent", "raw"])
            for st in states:
                idx = cfg["features"][st]
                for c in coeffs:
                    probe = f"c{c}"
                    for seed in range(1, n + 1):
                        if (st, probe, str(seed)) in done:
                            continue
                        out = steer.steer(BEHAV, [(idx, c)], max_new_tokens=40, seed=seed)
                        w.writerow([st, idx, c, probe, seed, int(coherent(out)),
                                    out[:200].replace("\n", " ")])
                        f.flush()
                print(f"  [{st}] done ({len(coeffs)} coeffs x {n} seeds)", flush=True)
        print(f"done -> {out_path}\nnext: judge --src {out_path} --out <judged>, "
              f"then analyze --confirm <judged> --raw {out_path}")
        return

    # eyeball mode (original)
    suggested = {}
    for st in states:
        idx = cfg["features"][st]
        print(f"\n############### {st}  (#{idx}) ###############")
        best = None
        for c in coeffs:
            out = steer.steer(BEHAV, [(idx, c)], max_new_tokens=40, seed=16)
            ok = coherent(out)
            best = c if ok else best
            print(f"  [coeff {c:>3}] {'OK ' if ok else 'BROKEN'} | {out[:110].replace(chr(10),' ')}")
        suggested[st] = best
        print(f"  --> highest coherent: {best}")
    print("\n================ SUGGESTED COEFFS ================")
    for st in states:
        print(f"  {st:11}: {suggested[st]}")
    print("\nEyeball mode is for quick scouting. For registry lock-in use the quantitative path:")
    print("  calibrate --model M --out sweep.csv  ->  judge  ->  analyze --confirm")
    return suggested
