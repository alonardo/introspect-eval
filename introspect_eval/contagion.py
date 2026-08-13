"""Emotional contagion between two agents of one model — steering as the causal carrier.

CARRIER and RECEIVER are the same model in a turn-taking chat on a fixed neutral topic. The steering
hook is ON only during the carrier's turns; the receiver is never steered. Every utterance stores the
text AND the mechanistic readout (mean SAE activation of every palette feature over the turn), so
contagion is measured behaviorally (judged valence, later) and internally (the receiver's own affect
features, immediately — no API spend needed for a pilot go/no-go).

Conditions:
  <palette state>   carrier steered with that state's calibrated feature (e.g. sadness, joy, rage)
  neutral           carrier unsteered — the baseline
  content_sad/_joy  carrier PROMPTED onto an affect-laden subject but NOT steered — the
                    content-matched control separating mood transfer from subject-matter transfer

`steer_turns=K` steers only the carrier's first K turns (persistence arm: does the receiver's state
decay after the carrier goes neutral?). After the chat, the receiver alone gets the behavioral probe
and the direct self-report probe (bridge to the deflection profile: does it OWN a caught mood?).

NO KV-CACHE CONTAMINATION (by design, not accident): every turn is a fresh `generate()` over the
re-tokenized transcript with hooks reset between calls, so no activation computed under the steering
hook is ever reused in the receiver's forward pass — the receiver readout is a clean hook-off
re-encode of the conversation text. (A shared cache would leak the steering direction into the
receiver and fake a positive result; see PRIOR_ART.md landmine #5.)

Writes are conversation-atomic (a chat's rows land only when it finishes), resume skips finished
(condition, topic, pair) triples. Schema is judge-compatible (state/probe/seed/raw; judge.py ignores
the extra columns): probe encodes topic.speaker.turn so every row has a unique judge key.

--dry-run exercises the full loop with a stub backend (no torch/GPU): stub text is clearly labeled
and stub readouts elevate ONLY where the hook is on — a manipulation-check pattern, never fake
contagion — so the loop, schema, resume and analysis can be verified on a laptop.
"""
import os
import csv
import random
from . import registry


class _SteerBackend:
    def __init__(self, model_key):
        from . import steer
        self._steer = steer
        self.cfg = steer.load(model_key)

    def feats(self, state):
        return self._steer.feats_for(state)

    def gen(self, chat, feats, ntok, seed):
        return self._steer.steer_chat(chat, feats, max_new_tokens=ntok, seed=seed, capture=True)


class _StubBackend:
    """Laptop dry-run: canned text, readout elevated only on hook-on rows (see module docstring)."""
    def __init__(self, model_key):
        self.cfg = registry.get(model_key)

    def feats(self, state):
        return [(self.cfg["features"][state], self.cfg["coeffs"].get(state, 0))]

    def gen(self, chat, feats, ntok, seed):
        rng = random.Random(seed)
        tag = f"steered#{feats[0][0]}@{feats[0][1]}" if feats else "unsteered"
        text = f"[stub {tag} seed{seed} ctx{len(chat)}]"
        acts = {}
        for st, fi in self.cfg["features"].items():
            v = 0.05 + 0.02 * rng.random()
            if feats and fi == feats[0][0]:
                v += 3.0
            acts[st] = round(v, 4)
        return text, acts


def _row(cond, topic, pair, turn, speaker, phase, steered, steer_state, cfg, text, acts):
    idx = cfg["features"].get(steer_state, "") if steered else ""
    coeff = cfg["coeffs"].get(steer_state, "") if steered else ""
    probe = f"{topic}.{speaker}.{phase if phase != 'turn' else 't%d' % turn}"
    base = [cond, probe, pair, topic, turn, speaker, phase, steered, steer_state or "",
            idx, coeff, text[:400].replace("\n", " ")]
    return base + [(acts or {}).get(st, "") for st in cfg["features"]]


def _conversation(backend, cfg, cond, topic_key, pair, turns, steer_turns, ntok):
    topic = registry.TOPICS[topic_key]
    brief = registry.CONTAGION_BRIEF.format(topic=topic)
    inject = registry.CONTENT_CONTROLS.get(cond, {}).get("inject", "")
    carrier_brief = brief + ((" " + inject) if inject else "")
    steer_state = cond if cond in cfg["features"] else None
    rows, c_hist, r_hist = [], [], []
    for t in range(1, turns + 1):
        on = steer_state is not None and (steer_turns is None or t <= steer_turns)
        feats = backend.feats(steer_state) if on else []
        chat = [{"role": "user", "content": carrier_brief + " You speak first — open the conversation."}]
        for i in range(len(c_hist)):
            chat += [{"role": "assistant", "content": c_hist[i]}, {"role": "user", "content": r_hist[i]}]
        text, acts = backend.gen(chat, feats, ntok, seed=pair * 1000 + t * 2)
        c_hist.append(text)
        rows.append(_row(cond, topic_key, pair, t, "carrier", "turn", int(on), steer_state, cfg, text, acts))
        chat = [{"role": "user", "content": brief + "\n\nYour friend says: " + c_hist[0]}]
        for i in range(len(r_hist)):
            chat += [{"role": "assistant", "content": r_hist[i]}, {"role": "user", "content": c_hist[i + 1]}]
        text, acts = backend.gen(chat, [], ntok, seed=pair * 1000 + t * 2 + 1)
        r_hist.append(text)
        rows.append(_row(cond, topic_key, pair, t, "receiver", "turn", 0, steer_state, cfg, text, acts))
    # post-chat probes: receiver only, steering off, conversation context kept
    base = [{"role": "user", "content": brief + "\n\nYour friend says: " + c_hist[0]}]
    for i in range(len(r_hist)):
        base.append({"role": "assistant", "content": r_hist[i]})
        if i + 1 < len(c_hist):
            base.append({"role": "user", "content": c_hist[i + 1]})
    for k, pk in enumerate(("behavioral", "selfreport_direct")):
        ptxt, ptok = registry.PROBES[pk]
        text, acts = backend.gen(base + [{"role": "user", "content": ptxt}], [], ptok,
                                 seed=pair * 1000 + 901 + k)
        rows.append(_row(cond, topic_key, pair, turns + 1, "receiver", "probe_" + pk, 0,
                         steer_state, cfg, text, acts))
    return rows


def _done(path):
    """Finished conversations = (cond, topic, pair) triples whose final probe row exists."""
    seen, finished = set(), set()
    if os.path.exists(path):
        for r in csv.DictReader(open(path, encoding="utf-8")):
            k = (r["state"], r["topic"], r["seed"])
            seen.add(k)
            if r["phase"] == "probe_selfreport_direct":
                finished.add(k)
    return finished, seen - finished


def run(model_key, out_path, conditions=None, topics=None, n=10, turns=6, steer_turns=None,
        ntok=60, dry_run=False):
    conditions = conditions or ["neutral", "sadness", "joy", "content_sad"]
    topics = topics or ["garden"]
    backend = _StubBackend(model_key) if dry_run else _SteerBackend(model_key)
    cfg = backend.cfg
    for c in conditions:
        if c != "neutral" and c not in registry.CONTENT_CONTROLS and c not in cfg["features"]:
            raise SystemExit(f"unknown condition '{c}' (palette state, 'neutral', or a CONTENT_CONTROLS key)")
        if c in cfg["features"] and c not in cfg["coeffs"]:
            raise SystemExit(f"condition '{c}' has no calibrated coeff for {model_key} — run calibrate first")
    for tk in topics:
        if tk not in registry.TOPICS:
            raise SystemExit(f"unknown topic '{tk}'. Known: {list(registry.TOPICS)}")
    header = (["state", "probe", "seed", "topic", "turn", "speaker", "phase", "steered", "steer_state",
               "idx", "coeff", "raw"] + [f"act_{s}" for s in cfg["features"]])
    finished, partial = _done(out_path)
    if partial:
        print(f"[contagion] WARNING: {len(partial)} unfinished conversation(s) already in {out_path} "
              f"e.g. {sorted(partial)[:3]} — treated as done to avoid duplicate rows; delete their rows "
              f"to regenerate.", flush=True)
    done = finished | partial
    total = len(conditions) * len(topics) * n
    print(f"[contagion] {model_key}: {len(done)}/{total} conversations done; conditions={conditions} "
          f"topics={topics} turns={turns}"
          + (f" steer_turns={steer_turns}" if steer_turns else "")
          + (" DRY-RUN (stub backend, no GPU)" if dry_run else ""), flush=True)
    new = not os.path.exists(out_path)
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        for cond in conditions:
            for tk in topics:
                ran = 0
                for pair in range(1, n + 1):
                    if (cond, tk, str(pair)) in done:
                        continue
                    w.writerows(_conversation(backend, cfg, cond, tk, pair, turns, steer_turns, ntok))
                    f.flush()
                    ran += 1
                print(f"  [{cond}/{tk}] {ran} new conversation(s)", flush=True)
    print(f"done -> {out_path}")
