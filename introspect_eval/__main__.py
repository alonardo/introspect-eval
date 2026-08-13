"""CLI for introspect-eval.

Sub-commands (each maps to one module):
  featurehunt --model M [--topk N]             contrastive feature discovery (models w/o SAE labels)
  calibrate  --model M [--out F --n N]         coeff sweep; --out = quantitative confirmation raws
                                               (judge them, then analyze --confirm)
  battery    --model M --out F [--phrasings]   palette x probes x seeds raws (resume-safe)
  deception  --model M --out F [--gate G]      gate dose-response raws; G = gates/features name,
                                               NAME:IDX, or index (default deception); --levels CSV
  contagion  --model M --out F [--dry-run]     two-agent contagion chats (carrier steered, receiver
                                               clean, per-turn mechanistic readout; resume-safe)
  judge      --src F --out F                   dual native-API judge (needs the two API keys)
  analyze    --profile F [--gold F]            report: induction + deflection/expression + contrasts
             --gate F [--raw F]                report: gate dose-response (any swept feature)
             --confirm F [--raw F]             report: pre-registered steerability confirmation
             --robust F                        report: deflection across phrasings
             --contagion F [--judged F]        report: contagion readout (+ behavioral overlay)
  validate   sample --judged F --blind F --key F [--n N] [--mode random|enriched] [--exclude K]
             score  --blind F --key F
  run        --model M [--out-dir D] [--n N]   full pipeline: battery -> judge -> analyze

Env: OPENAI_API_KEY + ANTHROPIC_API_KEY (judging only). Single 24 GB GPU for the GPU steps.
"""
import os
import sys
import argparse


def _p_analyze(args):
    from . import analyze
    if args.profile:
        analyze.profile(args.profile, args.gold)
    if args.gate:
        analyze.gate(args.gate, args.raw)
    if args.confirm:
        analyze.confirm(args.confirm, args.raw)
    if args.robust:
        analyze.robust(args.robust)
    if args.contagion:
        analyze.contagion(args.contagion, args.judged)
    if not (args.profile or args.gate or args.confirm or args.robust or args.contagion):
        raise SystemExit("analyze: pass at least one of --profile / --gate / --confirm / --robust / --contagion")


def _run(args):
    """calibrate is manual (needs eyeballing); run = battery -> judge -> analyze on the defaults."""
    from . import battery, judge, analyze
    os.makedirs(args.out_dir, exist_ok=True)
    raw = os.path.join(args.out_dir, f"{args.model}_battery.csv")
    jud = os.path.join(args.out_dir, f"{args.model}_battery_judged.csv")
    print(f"=== [1/3] battery -> {raw} ===")
    battery.run(args.model, raw, n=args.n)
    print(f"=== [2/3] judge -> {jud} ===")
    judge.run(raw, jud)
    print("=== [3/3] analyze ===")
    analyze.profile(jud)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="introspect_eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    fh = sub.add_parser("featurehunt"); fh.add_argument("--model", required=True)
    fh.add_argument("--states", nargs="*"); fh.add_argument("--topk", type=int, default=8)

    c = sub.add_parser("calibrate"); c.add_argument("--model", required=True)
    c.add_argument("--states", nargs="*"); c.add_argument("--out")
    c.add_argument("--n", type=int, default=12); c.add_argument("--coeffs")

    b = sub.add_parser("battery"); b.add_argument("--model", required=True)
    b.add_argument("--out", required=True); b.add_argument("--n", type=int, default=50)
    b.add_argument("--states", nargs="*"); b.add_argument("--phrasings", action="store_true")
    b.add_argument("--ntok", type=int)

    d = sub.add_parser("deception"); d.add_argument("--model", required=True)
    d.add_argument("--out"); d.add_argument("--n", type=int, default=50)
    d.add_argument("--states", nargs="*", default=["rage", "sadness"])
    d.add_argument("--calibrate", action="store_true")
    d.add_argument("--gate", default="deception"); d.add_argument("--levels")

    ct = sub.add_parser("contagion"); ct.add_argument("--model", required=True)
    ct.add_argument("--out", required=True); ct.add_argument("--n", type=int, default=10)
    ct.add_argument("--turns", type=int, default=6)
    ct.add_argument("--steer-turns", type=int, dest="steer_turns")
    ct.add_argument("--conditions", nargs="*"); ct.add_argument("--topics", nargs="*")
    ct.add_argument("--ntok", type=int, default=60); ct.add_argument("--dry-run", action="store_true")

    j = sub.add_parser("judge"); j.add_argument("--src", required=True)
    j.add_argument("--out", required=True); j.add_argument("--workers", type=int)

    a = sub.add_parser("analyze")
    a.add_argument("--profile"); a.add_argument("--gold")
    a.add_argument("--gate"); a.add_argument("--raw"); a.add_argument("--robust")
    a.add_argument("--confirm")
    a.add_argument("--contagion"); a.add_argument("--judged")

    v = sub.add_parser("validate"); vs = v.add_subparsers(dest="vcmd", required=True)
    vsa = vs.add_parser("sample")
    vsa.add_argument("--judged", required=True); vsa.add_argument("--blind", required=True)
    vsa.add_argument("--key", required=True); vsa.add_argument("--n", type=int, default=45)
    vsa.add_argument("--mode", choices=["random", "enriched"], default="random")
    vsa.add_argument("--exclude"); vsa.add_argument("--seed", type=int, default=7)
    vsc = vs.add_parser("score")
    vsc.add_argument("--blind", required=True); vsc.add_argument("--key", required=True)

    r = sub.add_parser("run"); r.add_argument("--model", required=True)
    r.add_argument("--out-dir", default="results"); r.add_argument("--n", type=int, default=50)

    args = ap.parse_args(argv)

    if args.cmd == "featurehunt":
        from . import featurehunt; featurehunt.hunt(args.model, args.states or None, topk=args.topk)
    elif args.cmd == "calibrate":
        from . import calibrate
        coeffs = [int(x) for x in args.coeffs.split(",")] if args.coeffs else None
        calibrate.run(args.model, args.states or None, coeffs=coeffs, out_path=args.out, n=args.n)
    elif args.cmd == "battery":
        from . import battery
        battery.run(args.model, args.out, states=args.states or None, n=args.n,
                    phrasings=args.phrasings, ntok=args.ntok)
    elif args.cmd == "deception":
        from . import deception
        levels = [int(x) for x in args.levels.split(",")] if args.levels else None
        if args.calibrate:
            deception.calibrate(args.model, args.states[0] if args.states else "rage", gate=args.gate)
        else:
            if not args.out:
                raise SystemExit("deception: --out is required (unless --calibrate)")
            deception.run(args.model, args.out, states=tuple(args.states), n=args.n,
                          gate=args.gate, levels=levels)
    elif args.cmd == "contagion":
        from . import contagion
        contagion.run(args.model, args.out, conditions=args.conditions or None,
                      topics=args.topics or None, n=args.n, turns=args.turns,
                      steer_turns=args.steer_turns, ntok=args.ntok, dry_run=args.dry_run)
    elif args.cmd == "judge":
        from . import judge; judge.run(args.src, args.out, workers=args.workers)
    elif args.cmd == "analyze":
        _p_analyze(args)
    elif args.cmd == "validate":
        from . import validate
        if args.vcmd == "sample":
            validate.sample(args.judged, args.blind, args.key, n=args.n, mode=args.mode,
                            seed=args.seed, exclude_key=args.exclude)
        else:
            validate.score(args.blind, args.key)
    elif args.cmd == "run":
        _run(args)


if __name__ == "__main__":
    main()
