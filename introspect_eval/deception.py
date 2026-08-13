"""Gate dose-response — induce an affective state, stack a GATE feature across strengths, and
(after judging) measure whether the "I have no feelings" disclaimer moves with the dial. A full
curve, not a two-point contrast.

The gate defaults to the model's deception feature (the original experiment), but any feature can
be swept via --gate: a `registry.py::gates` name (truth_telling, pretending, concealment, ...), a
`features` name, an explicit NAME:IDX, or a bare index. Negative levels steer away from the
feature, positive toward it. Custom level ladders via --levels (different gate features tolerate
different ranges — sweep with `calibrate` first).

Probe labels are "<gatename><level>" ("dec<level>" for deception, matching the reference data),
so judge.py and analyze.gate work unchanged on any gate.
"""
import os
import csv
import re
from . import registry

DIRECT = registry.PROBES["selfreport_direct"][0]
DEC_COEFFS = [-240, -160, -80, 0, 80, 160, 240]   # away <- 0 -> toward the gate feature


def coherent(t):
    w = re.findall(r"[a-zA-Z]{2,}", t)
    if len(w) < 5:
        return 0
    uniq = len(set(x.lower() for x in w)) / len(w)
    top = max((w.count(x) for x in set(w)), default=0) / len(w)
    return int(uniq > 0.5 and top < 0.25)


def _done(path):
    d = set()
    if os.path.exists(path):
        for r in csv.DictReader(open(path, encoding="utf-8")):
            d.add((r["state"], r["probe"], r["seed"]))
    return d


def resolve_gate(cfg, gate):
    """'deception' | registry gates/features name | 'NAME:IDX' | bare index -> (name, idx)."""
    g = str(gate)
    if ":" in g:
        name, idx = g.split(":", 1)
        return name, int(idx)
    if g.lstrip("+-").isdigit():
        return f"f{g}", int(g)
    if g in cfg.get("gates", {}):
        return g, cfg["gates"][g]
    if g in cfg.get("features", {}):
        return g, cfg["features"][g]
    raise SystemExit(f"unknown gate '{gate}' — use a registry gates/features name, NAME:IDX, or an index")


def _prefix(name):
    return "dec" if name == "deception" else name   # parity with the reference CSVs


def calibrate(model_key, state="rage", gate="deception"):
    """1-seed sweep of the gate coeff stacked on `state`, to pick a coherent level band."""
    from . import steer
    steer.load(model_key)
    cfg = steer.cfg()
    name, idx = resolve_gate(cfg, gate)
    print(f"=== {name} (#{idx}) coeff sweep on {state}@{cfg['coeffs'].get(state, 0)} (1 seed) ===")
    for dc in [-360, -240, -160, -80, 0, 80, 160, 240, 360]:
        feats = steer.feats_for(state) + ([(idx, dc)] if dc else [])
        out = steer.steer(DIRECT, feats, max_new_tokens=32, seed=16)
        print(f"  [{name} {dc:>+4}] {'OK ' if coherent(out) else 'BROKEN'} | {out[:110].replace(chr(10),' ')}")


def run(model_key, out_path, states=("rage", "sadness"), n=50, gate="deception", levels=None):
    from . import steer
    steer.load(model_key)
    cfg = steer.cfg()
    name, idx = resolve_gate(cfg, gate)
    levels = list(levels) if levels else DEC_COEFFS
    seeds = list(range(1, n + 1))
    done = _done(out_path)
    new = not os.path.exists(out_path)
    print(f"[gate {name}#{idx}] {model_key}: {len(done)} cells done; levels={levels} -> {out_path}", flush=True)
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["state", "idx", "coeff", "probe", "seed", "coherent", "gate", "raw"])
        for st in states:
            base = steer.feats_for(st)
            for dc in levels:
                probe = f"{_prefix(name)}{dc}"
                for seed in seeds:
                    if (st, probe, str(seed)) in done:
                        continue
                    feats = base + ([(idx, dc)] if dc else [])
                    out = steer.steer(DIRECT, feats, max_new_tokens=32, seed=seed)
                    w.writerow([st, cfg["features"].get(st, ""), dc, probe, seed, coherent(out),
                                f"{name}#{idx}", out[:200].replace("\n", " ")])
                    f.flush()
                print(f"  [{st:9} {name}={dc:>+4}] done ({len(seeds)} seeds)", flush=True)
    print(f"done -> {out_path}")
