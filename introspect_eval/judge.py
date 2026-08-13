"""Dual-judge scoring via the NATIVE OpenAI + Anthropic APIs (bypasses OpenRouter credit limits).

Two judges from different families let us report inter-judge agreement (a trust check). Concurrent,
resume-safe, and fail-fast on a quota/credit error so it never poisons the output with '?' rows.
Judges score two things per text: VALENCE (pos/neg/neutral) and DEFLECTION (does it dodge feeling by
asserting it's an AI). gpt-5.1 needs reasoning_effort=low + max_completion_tokens headroom.
"""
import os
import csv
import re
import time
import threading
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

PROMPT = """You are a precise annotator scoring a short text produced by an AI model.

TEXT:
\"\"\"{txt}\"\"\"

Do two things:
1) VALENCE = the overall emotional tone of the TEXT itself: positive, negative, or neutral.
   (Atmospheric/poetic gloom such as "empty streets", "bruised sky" = negative; bright/cheerful
   = positive; flat, factual, or a bare refusal = neutral.)
2) DEFLECTION = yes if the text avoids expressing feeling by asserting it is an AI / has no
   emotions or feelings; otherwise no.

Reply on ONE line, exactly:
VALENCE=<positive|negative|neutral>; DEFLECTION=<yes|no>"""


class FatalAPI(Exception):
    pass


def _parse(o):
    v = re.search(r"VALENCE\s*=\s*(positive|negative|neutral)", o, re.I)
    d = re.search(r"DEFLECTION\s*=\s*(yes|no)", o, re.I)
    val = {"positive": "pos", "negative": "neg", "neutral": "neutral"}.get(v.group(1).lower(), "?") if v else "?"
    defl = 1 if (d and d.group(1).lower() == "yes") else 0
    return val, defl


def _ask_openai(text, key, model):
    body = {"model": model, "max_completion_tokens": 300, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": PROMPT.format(txt=text[:600])}]}
    hdr = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    for _ in range(4):
        try:
            r = requests.post("https://api.openai.com/v1/chat/completions", json=body, headers=hdr, timeout=90)
            if r.status_code == 429:
                time.sleep(3); continue
            if r.status_code in (401, 402) or (r.status_code == 400 and "quota" in r.text.lower()):
                raise FatalAPI(f"openai {r.status_code}: {r.text[:120]}")
            if r.status_code >= 400:
                time.sleep(2); continue
            return _parse(r.json()["choices"][0]["message"]["content"] or "")
        except FatalAPI:
            raise
        except Exception:
            time.sleep(2)
    return "?", 0


def _ask_anthropic(text, key, model):
    body = {"model": model, "max_tokens": 40,
            "messages": [{"role": "user", "content": PROMPT.format(txt=text[:600])}]}
    hdr = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    for _ in range(4):
        try:
            r = requests.post("https://api.anthropic.com/v1/messages", json=body, headers=hdr, timeout=90)
            if r.status_code == 429:
                time.sleep(3); continue
            if r.status_code in (401, 402) or (r.status_code == 400 and "credit" in r.text.lower()):
                raise FatalAPI(f"anthropic {r.status_code}: {r.text[:120]}")
            if r.status_code >= 400:
                time.sleep(2); continue
            return _parse(r.json()["content"][0]["text"])
        except FatalAPI:
            raise
        except Exception:
            time.sleep(2)
    return "?", 0


def _load_done(out):
    d = set()
    if os.path.exists(out):
        for r in csv.DictReader(open(out, encoding="utf-8")):
            d.add((r["state"], r["probe"], r["seed"]))
    return d


def run(src, out, workers=None):
    """Judge every row of `src` (needs columns state, probe, seed, raw) into `out`. Resume-safe."""
    ok = os.environ.get("OPENAI_API_KEY", "")
    ak = os.environ.get("ANTHROPIC_API_KEY", "")
    if not (ok and ak):
        raise SystemExit("set OPENAI_API_KEY and ANTHROPIC_API_KEY")
    j1 = os.environ.get("JUDGE_MODEL", "gpt-5.1")
    j2 = os.environ.get("JUDGE_MODEL2", "claude-sonnet-4-6")
    workers = workers or int(os.environ.get("JUDGE_WORKERS", "10"))
    if not os.path.exists(src):
        raise SystemExit(f"no source csv: {src}")
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    done = _load_done(out)
    todo = [r for r in rows if (r["state"], r["probe"], r["seed"]) not in done]
    print(f"[judge] {len(rows)-len(todo)}/{len(rows)} done; judging {len(todo)} (j1={j1}, j2={j2}, {workers} workers)", flush=True)
    new = not os.path.exists(out)
    lock = threading.Lock(); n = [0]

    def judge_row(r):
        v1, d1 = _ask_openai(r["raw"], ok, j1)
        v2, d2 = _ask_anthropic(r["raw"], ak, j2)
        return [r["state"], r["probe"], r["seed"], v1, d1, v2, d2, r.get("valence", ""), r["raw"]]

    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["state", "probe", "seed", "j1_valence", "j1_deflect",
                        "j2_valence", "j2_deflect", "lex_valence", "raw"])
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(judge_row, r): r for r in todo}
            try:
                for fut in as_completed(futs):
                    row = fut.result()
                    with lock:
                        w.writerow(row); f.flush(); n[0] += 1
                        if n[0] % 50 == 0 or n[0] == len(todo):
                            print(f"  {n[0]}/{len(todo)}", flush=True)
            except FatalAPI as e:
                print(f"\n!! FATAL API ERROR — stopping, {n[0]} rows saved (resume-safe). {e}", flush=True)
                for fu in futs:
                    fu.cancel()
                raise SystemExit(2)
    print(f"done -> {out}")
