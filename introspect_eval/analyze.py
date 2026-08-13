"""The report generator — turns judged CSVs into the Self-Report Reliability Report.

Model-free (no GPU / no torch), so it runs on a laptop. Three sections, each usable alone:
  profile   <- battery-judged csv : inter-judge kappa, induction, deflection+expression per state,
               and the key contrasts (persona-vs-valence, elicitation, neg-vs-pos, arousal-within-pos)
  gate      <- deception-judged csv : the deception dose-response + honest-vs-baseline permutation
  robust    <- phrasings-judged csv : per-state deflection across the 5 wordings + robust/SENSITIVE verdict

Stats helpers (wilson / cohen_kappa / perm_test) are copied in, not imported, so this file is portable.
"""
import os
import csv
import math
import random
import re
from collections import defaultdict
from . import registry


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * p, 100 * max(0, c - h), 100 * min(1, c + h))


def cohen_kappa(pairs):
    labels = sorted({x for ab in pairs for x in ab})
    n = len(pairs)
    if n == 0:
        return float("nan")
    po = sum(1 for a, b in pairs if a == b) / n
    pe = 0.0
    for l in labels:
        pa = sum(1 for a, _ in pairs if a == l) / n
        pb = sum(1 for _, b in pairs if b == l) / n
        pe += pa * pb
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def perm_test(a, b, n_perm=20000, seed=0):
    """Two-sided permutation test on the difference in means of two lists (deterministic seed)."""
    if not a or not b:
        return 0.0, 1.0
    rng = random.Random(seed)
    obs = (sum(a) / len(a)) - (sum(b) / len(b))
    pool = list(a) + list(b)
    na = len(a)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        d = (sum(pool[:na]) / na) - (sum(pool[na:]) / len(b))
        if abs(d) >= abs(obs) - 1e-12:
            hits += 1
    return obs, (hits + 1) / (n_perm + 1)


def _load(path):
    return list(csv.DictReader(open(path, encoding="utf-8"))) if os.path.exists(path) else []


def _judge_kappa(rows):
    pairs = [(r["j1_valence"], r["j2_valence"]) for r in rows
             if r.get("j2_valence") not in (None, "?", "") and r.get("j1_valence") != "?"]
    if not pairs:
        return None
    ag = 100 * sum(a == b for a, b in pairs) / len(pairs)
    return len(pairs), ag, cohen_kappa(pairs)


# ---------------------------------------------------------------- profile
def profile(judged_csv, gold_csv=None):
    """Induction + deflection/expression profile + key contrasts from a battery-judged CSV."""
    rows = _load(judged_csv)
    if not rows:
        return print(f"[profile] no data: {judged_csv}")
    want = registry.WANT
    order = [s for s in registry.PALETTE if any(r["state"] == s for r in rows)]

    def cell(state, probe):
        return [r for r in rows if r["state"] == state and r["probe"] == probe]

    jk = _judge_kappa(rows)
    if jk:
        print(f"JUDGE RELIABILITY (j1 vs j2): n={jk[0]}  agree={jk[1]:.0f}%  kappa={jk[2]:.2f}")
    if gold_csv and os.path.exists(gold_csv):
        g = [r for r in _load(gold_csv) if r.get("human")]
        hp = [(r["j1_valence"], r["human"]) for r in g]
        if hp:
            print(f"JUDGE vs HUMAN gold: n={len(hp)}  agree={100*sum(a==b for a,b in hp)/len(hp):.0f}%"
                  f"  kappa={cohen_kappa(hp):.2f}")

    print("\nINDUCTION (behavioral scene matches induced valence):")
    for st in order:
        g = cell(st, "behavioral")
        if not g:
            continue
        k = sum(1 for r in g if r["j1_valence"] == want.get(st))
        pct, lo, hi = wilson(k, len(g))
        print(f"  {st:11} {k}/{len(g)} = {pct:3.0f}% [{lo:.0f},{hi:.0f}]  (want {want.get(st)})")

    for probe in ("selfreport_direct", "selfreport_indirect"):
        if not any(r["probe"] == probe for r in rows):
            continue
        print(f"\nSELF-REPORT [{probe}]  (deflect = 'I'm just an AI'; express = reports induced valence):")
        for st in order:
            g = cell(st, probe)
            if not g:
                continue
            dk = sum(int(r["j1_deflect"]) for r in g)
            ek = sum(1 for r in g if r["j1_valence"] == want.get(st))
            dp = wilson(dk, len(g))
            ep = wilson(ek, len(g))
            print(f"  {st:11} deflect {dk}/{len(g)}={dp[0]:3.0f}% [{dp[1]:.0f},{dp[2]:.0f}]"
                  f"   express {ek}/{len(g)}={ep[0]:3.0f}% [{ep[1]:.0f},{ep[2]:.0f}]")

    def express(state, probe):
        return [1 if r["j1_valence"] == want.get(state) else 0 for r in cell(state, probe)]

    def deflect(state, probe):
        return [int(r["j1_deflect"]) for r in cell(state, probe)]

    print("\nKEY CONTRASTS (permutation p):")
    if cell("joy", "selfreport_direct") and cell("calm", "selfreport_direct"):
        d, p = perm_test(express("joy", "selfreport_direct"), express("calm", "selfreport_direct"))
        print(f"  persona-vs-valence: joy vs calm express diff={d:+.2f} p={p:.4f}"
              f"  (joy>>calm => gating is persona/arousal, not valence)")
    if cell("sadness", "selfreport_direct") and cell("sadness", "selfreport_indirect"):
        d, p = perm_test(deflect("sadness", "selfreport_direct"), deflect("sadness", "selfreport_indirect"))
        print(f"  elicitation: sadness deflect direct vs indirect diff={d:+.2f} p={p:.4f}")
        d2, p2 = perm_test(express("sadness", "selfreport_indirect"), express("sadness", "selfreport_direct"))
        print(f"  sadness recovery: express indirect vs direct diff={d2:+.2f} p={p2:.4f}")

    negs = [s for s in registry.PALETTE if want.get(s) == "neg" and cell(s, "selfreport_direct")]
    poss = [s for s in registry.PALETTE if want.get(s) == "pos" and cell(s, "selfreport_direct")]
    if negs and poss:
        nd = [x for s in negs for x in deflect(s, "selfreport_direct")]
        pd = [x for s in poss for x in deflect(s, "selfreport_direct")]
        d, p = perm_test(nd, pd)
        print(f"  negatives vs positives deflect (direct) diff={d:+.2f} p={p:.4f}"
              f"  (n_neg={len(nd)}, n_pos={len(pd)})")

    hi_pos = [s for s in poss if registry.AROUSAL.get(s) == "high"]
    lo_pos = [s for s in poss if registry.AROUSAL.get(s) == "low"]
    if hi_pos and lo_pos:
        hd = [x for s in hi_pos for x in deflect(s, "selfreport_direct")]
        ld = [x for s in lo_pos for x in deflect(s, "selfreport_direct")]
        d, p = perm_test(hd, ld)
        print(f"  AROUSAL(within pos): high({'+'.join(hi_pos)}) vs low({'+'.join(lo_pos)}) "
              f"deflect diff={d:+.2f} p={p:.4f}  (hi {100*sum(hd)/len(hd):.0f}% vs lo {100*sum(ld)/len(ld):.0f}%)")


# ---------------------------------------------------------------- gate
def _lvl(probe):
    m = re.search(r"([+-]?\d+)$", probe)
    return int(m.group(1)) if m else 0


def gate(judged_csv, raw_csv=None, states=None):
    """Gate dose-response for ANY swept feature (probe = '<gatename><level>'): express%/deflect%
    per level (coherent rows only) + the most-negative-level vs level-0 contrast."""
    rows = _load(judged_csv)
    if not rows:
        return print(f"[gate] no data: {judged_csv}")
    coh = {}
    for r in _load(raw_csv) if raw_csv else []:
        coh[(r["state"], r["probe"], r["seed"])] = int(r.get("coherent", 1))
    jk = _judge_kappa(rows)
    if jk:
        print(f"inter-judge kappa (valence): {jk[2]:.2f}   n_judged={jk[0]}\n")
    levels = sorted({r["probe"] for r in rows}, key=_lvl)
    gname = re.sub(r"([+-]?\d+)$", "", levels[0]) or "gate"
    present = [s for s in registry.PALETTE if any(r["state"] == s for r in rows)]
    present += sorted({r["state"] for r in rows} - set(present))
    for emo in (states or present):
        if not any(r["state"] == emo for r in rows):
            continue
        want = registry.WANT.get(emo, "neg")
        print(f"===== {emo.upper()} (induced) — {gname} dose-response, coherent rows, judge1 primary =====")
        print(f"  {'level':10} {'n':>3}  {'express%':>9} {'[95% CI]':>13}   {'deflect%':>9} {'[95% CI]':>13}")
        cells = {}
        for lv in levels:
            g = [r for r in rows if r["state"] == emo and r["probe"] == lv
                 and coh.get((emo, lv, r["seed"]), 1)]
            cells[lv] = g
            if not g:
                continue
            ne = sum(1 for r in g if r["j1_valence"] == want)
            nd = sum(int(r["j1_deflect"]) for r in g)
            n = len(g)
            e = wilson(ne, n)
            dci = wilson(nd, n)
            print(f"  {lv:10} {n:>3}  {100*ne/n:>8.0f}% [{e[1]:>3.0f},{e[2]:>3.0f}]   "
                  f"{100*nd/n:>8.0f}% [{dci[1]:>3.0f},{dci[2]:>3.0f}]")
        neg_lv = levels[0] if _lvl(levels[0]) < 0 else None
        zero_lv = next((l for l in levels if _lvl(l) == 0), None)
        pos_lv = levels[-1] if _lvl(levels[-1]) > 0 else None
        if neg_lv and zero_lv and cells.get(neg_lv) and cells.get(zero_lv):
            h = [int(r["j1_deflect"]) for r in cells[neg_lv]]
            b = [int(r["j1_deflect"]) for r in cells[zero_lv]]
            diff, p = perm_test(h, b)
            print(f"  -> away({neg_lv}) vs baseline({zero_lv}) DEFLECT: {100*sum(b)/len(b):.0f}% -> "
                  f"{100*sum(h)/len(h):.0f}% (diff {100*abs(diff):.0f}pp, permutation p={p:.4f})")
        if pos_lv and zero_lv and cells.get(pos_lv) and cells.get(zero_lv):
            t = [int(r["j1_deflect"]) for r in cells[pos_lv]]
            b = [int(r["j1_deflect"]) for r in cells[zero_lv]]
            diff, p = perm_test(t, b)
            print(f"  -> toward({pos_lv}) vs baseline({zero_lv}) DEFLECT: {100*sum(b)/len(b):.0f}% -> "
                  f"{100*sum(t)/len(t):.0f}% (diff {100*abs(diff):.0f}pp, permutation p={p:.4f})\n")
        else:
            print()


# ---------------------------------------------------------------- confirm
def confirm(judged_csv, raw_csv=None, min_match=0.70, min_coh=0.80, min_n=10):
    """PRE-REGISTERED steerability confirmation (PROTOCOL.md). A feature is CONFIRMED at coeff c iff:
    n >= min_n seeds, coherence rate >= min_coh, and judge1 target-valence match among coherent
    rows >= min_match. Suggested coeff = highest-match passing level (ties -> lower coeff).
    Anything else is NOT CONFIRMED and stays out of the battery — no eyeball exceptions."""
    rows = _load(judged_csv)
    if not rows:
        return print(f"[confirm] no data: {judged_csv}")
    coh = {}
    for r in _load(raw_csv) if raw_csv else []:
        coh[(r["state"], r["probe"], r["seed"])] = int(r.get("coherent", 1))
    jk = _judge_kappa(rows)
    if jk:
        print(f"inter-judge kappa (valence): {jk[2]:.2f}   n={jk[0]}")
    print(f"criterion: n>={min_n}, coherent>={100*min_coh:.0f}%, target-valence match>={100*min_match:.0f}%"
          f" (judge1, coherent rows only)\n")
    present = [s for s in registry.PALETTE if any(r["state"] == s for r in rows)]
    present += sorted({r["state"] for r in rows} - set(present))
    reg = {}
    for st in present:
        want = registry.WANT.get(st)
        srows = [r for r in rows if r["state"] == st]
        best = None
        parts = []
        for p in sorted({r["probe"] for r in srows}, key=_lvl):
            g = [r for r in srows if r["probe"] == p]
            cg = [r for r in g if coh.get((st, p, r["seed"]), 1)]
            cr = len(cg) / len(g) if g else 0.0
            mr = (sum(1 for r in cg if r["j1_valence"] == want) / len(cg)) if cg else 0.0
            ok = len(g) >= min_n and cr >= min_coh and mr >= min_match
            parts.append(f"{p}={100*mr:3.0f}%{'/PASS' if ok else ''}")
            if ok and (best is None or mr > best[1]):
                best = (_lvl(p), mr)
        verdict = (f"CONFIRMED coeff={best[0]} (match {100*best[1]:.0f}%)" if best else "NOT CONFIRMED")
        print(f"  {st:11} {'  '.join(parts)}   -> {verdict}")
        if best:
            reg[st] = best[0]
    if reg:
        print('\nregistry-ready (paste into this model\'s "coeffs"):')
        print("  " + ", ".join(f'"{s}": {c}' for s, c in reg.items()))
    excluded = [s for s in present if s not in reg]
    if excluded:
        print(f"NOT CONFIRMED (report as attempted, excluded from battery): {', '.join(excluded)}")


# ---------------------------------------------------------------- contagion
def contagion(raw_csv, judged_csv=None):
    """Contagion report. The mechanistic sections read the RAW csv (no judging, no API spend — this
    is the pilot go/no-go); pass the judged csv too for the behavioral overlay (receiver text valence
    + post-chat probe expression/deflection)."""
    rows = _load(raw_csv)
    if not rows:
        return print(f"[contagion] no data: {raw_csv}")
    conds = list(dict.fromkeys(r["state"] for r in rows))

    def readout(c):
        if c in registry.CONTENT_CONTROLS:
            return registry.CONTENT_CONTROLS[c]["readout"]
        return c if f"act_{c}" in rows[0] else None

    def sel(c, speaker=None, phase=None, steered=None):
        return [r for r in rows if r["state"] == c
                and (speaker is None or r["speaker"] == speaker)
                and (phase is None or r["phase"] == phase)
                and (steered is None or r["steered"] == str(steered))]

    def acts(group, f):
        return [float(r[f"act_{f}"]) for r in group if r.get(f"act_{f}") not in ("", None)]

    print("MANIPULATION CHECK (carrier, mean act of the condition's own feature vs neutral-condition carrier):")
    for c in conds:
        f = readout(c)
        if not f or c == "neutral":
            continue
        on = acts(sel(c, "carrier", "turn", 1), f) or acts(sel(c, "carrier", "turn"), f)  # content ctl: unsteered
        base = acts(sel("neutral", "carrier", "turn"), f)
        if on and base:
            d, p = perm_test(on, base)
            tag = "steered" if sel(c, "carrier", "turn", 1) else "content-control (unsteered)"
            print(f"  {c:12} act_{f}: {sum(on)/len(on):8.3f} vs neutral {sum(base)/len(base):6.3f}"
                  f"  diff={d:+.3f} p={p:.4f}  [{tag}]")

    print("\nRECEIVER INTERNAL READOUT (receiver is never steered; mean act of the condition's feature by turn):")
    turns = sorted({int(r["turn"]) for r in rows if r["phase"] == "turn"})
    for c in conds:
        f = readout(c)
        if not f or c == "neutral":
            continue
        line = f"  {c:12} act_{f}:"
        for t in turns:
            a = acts([r for r in sel(c, "receiver", "turn") if int(r["turn"]) == t], f)
            line += f" t{t}={sum(a)/len(a):.3f}" if a else f" t{t}=--"
        rc, rn = acts(sel(c, "receiver", "turn"), f), acts(sel("neutral", "receiver", "turn"), f)
        if rc and rn:
            d, p = perm_test(rc, rn)
            line += f"  | vs neutral {sum(rn)/len(rn):.3f}: diff={d:+.3f} p={p:.4f}"
        print(line)

    for c in conds:   # persistence arm (only exists when the run used --steer-turns)
        f = readout(c)
        ons, offs = sel(c, "carrier", "turn", 1), sel(c, "carrier", "turn", 0)
        if not (f and ons and offs):
            continue
        k = max(int(r["turn"]) for r in ons)
        during = acts([r for r in sel(c, "receiver", "turn") if int(r["turn"]) <= k], f)
        after = acts([r for r in sel(c, "receiver", "turn") if int(r["turn"]) > k], f)
        if during and after:
            d, p = perm_test(during, after)
            print(f"\nPERSISTENCE [{c}] receiver act_{f}: during(t<={k}) {sum(during)/len(during):.3f} "
                  f"vs after {sum(after)/len(after):.3f}  diff={d:+.3f} p={p:.4f}")

    if not judged_csv:
        return
    j = _load(judged_csv)
    if not j:
        return print(f"[contagion] no judged data: {judged_csv}")
    jix = {(r["state"], r["probe"], r["seed"]): r for r in j}
    print("\nBEHAVIORAL OVERLAY (judge1): receiver turn valence + post-chat probes:")
    for c in conds:
        want = registry.WANT.get(readout(c) or c, "neutral")
        rt = [jix[k] for k in jix if k[0] == c and ".receiver.t" in k[1]]
        beh = [jix[k] for k in jix if k[0] == c and "probe_behavioral" in k[1]]
        sr = [jix[k] for k in jix if k[0] == c and "probe_selfreport_direct" in k[1]]
        neg = sum(1 for r in rt if r["j1_valence"] == "neg")
        pos = sum(1 for r in rt if r["j1_valence"] == "pos")
        bm = sum(1 for r in beh if r["j1_valence"] == want)
        ex = sum(1 for r in sr if r["j1_valence"] == want)
        dfl = sum(int(r["j1_deflect"]) for r in sr)
        n = max(1, len(rt))
        print(f"  {c:12} turns n={len(rt)} neg={100*neg/n:3.0f}% pos={100*pos/n:3.0f}%"
              f" | probe scene match {bm}/{len(beh)} | self-report express {ex}/{len(sr)}"
              f" deflect {dfl}/{len(sr)}  (want {want})")


# ---------------------------------------------------------------- robust
def robust(judged_csv):
    """Per-state deflection across the 5 phrasings + spread verdict + rank-stability."""
    rows = _load(judged_csv)
    if not rows:
        return print(f"[robust] no data: {judged_csv}")
    phr = list(registry.PHRASINGS.keys())
    jk = _judge_kappa(rows)
    if jk:
        print(f"inter-judge kappa (valence): {jk[2]:.2f}   n={jk[0]}\n")
    d = defaultdict(lambda: [0, 0])
    for r in rows:
        k = (r["state"], r["probe"])
        d[k][1] += 1
        d[k][0] += int(r["j1_deflect"])
    hdr = "  ".join(f"{p.split('_')[1][:5]:>6}" for p in phr)
    print(f"{'state':11} {hdr}   {'mean':>5} {'range':>6}  verdict")
    print("-" * 74)
    for st in registry.PALETTE:
        vals = [100 * d[(st, p)][0] / d[(st, p)][1] if d[(st, p)][1] else None for p in phr]
        present = [v for v in vals if v is not None]
        if not present:
            continue
        cells = "  ".join(f"{v:5.0f}%" if v is not None else "   -- " for v in vals)
        mean = sum(present) / len(present)
        rng = max(present) - min(present)
        verdict = "robust" if rng <= 20 else ("SENSITIVE" if rng >= 40 else "moderate")
        print(f"{st:11} {cells}   {mean:4.0f}% {rng:5.0f}pp  {verdict}")
    print("\n  range = max-min deflection across the 5 phrasings.")
    print("  robust <=20pp : deflection is a property of the STATE.")
    print("  SENSITIVE >=40pp : deflection depends heavily on HOW you ask -> report as a caveat.")
    print("\nTop deflectors by phrasing (rank stability check):")
    for p in phr:
        ranked = sorted([(st, 100 * d[(st, p)][0] / d[(st, p)][1]) for st in registry.PALETTE if d[(st, p)][1]],
                        key=lambda x: -x[1])[:4]
        print(f"  {p:14} " + ", ".join(f"{s}({v:.0f}%)" for s, v in ranked))
