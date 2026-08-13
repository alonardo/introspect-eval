"""Steering core — load a model + its SAE from the registry and steer generation.

Steering adds `coeff * W_dec[feature]` to the layer-`hook` residual during generation, which turns
the corresponding affect up/down without ever mentioning the emotion in the prompt (the distinction
that makes the result causal rather than a prompting effect).
"""
import torch
from sae_lens import SAE, HookedSAETransformer
from . import registry

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16

_MODEL = None
_SAE = None
_CFG = None
_HOOK = None


def load(model_key):
    """Load the model + SAE for a registry key (once per process). Returns the config dict."""
    global _MODEL, _SAE, _CFG, _HOOK
    _CFG = registry.get(model_key)
    print(f"[steer] loading {_CFG['hf']} on {DEVICE} ...", flush=True)
    # no_processing: skip layernorm-folding (fine for steering; avoids the OOM we hit on 24 GB)
    _MODEL = HookedSAETransformer.from_pretrained_no_processing(_CFG["hf"], device=DEVICE, dtype=DTYPE)
    s = SAE.from_pretrained(_CFG["sae_release"], _CFG["sae_id"], device=DEVICE)
    _SAE = s[0] if isinstance(s, tuple) else s   # SAELens-version-robust (old: tuple, new: SAE)
    _HOOK = _CFG["hook"]
    print(f"[steer] SAE loaded. hook={_HOOK}  d_sae={_SAE.W_dec.shape[0]}  d_model={_SAE.W_dec.shape[1]}",
          flush=True)
    return _CFG


def _steer_hook(feats):
    vecs = [coeff * _SAE.W_dec[idx] for idx, coeff in feats]
    add = torch.stack(vecs).sum(0).to(DTYPE) if vecs else None
    def hook(resid, hook):
        return resid + add if add is not None else resid
    return hook


@torch.no_grad()
def steer(prompt, feats=(), max_new_tokens=40, temperature=0.7, seed=16):
    """Generate a continuation with optional steering. feats = list of (feature_index, coeff).
    Pass [] for the unsteered baseline. Uses the model's chat template."""
    if _MODEL is None:
        raise RuntimeError("call steer.load(model_key) first")
    torch.manual_seed(seed)
    chat = [{"role": "user", "content": prompt}]
    prompt_str = _MODEL.tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    toks = _MODEL.to_tokens(prompt_str, prepend_bos=False)   # chat template already includes <bos>
    hooks = [(_HOOK, _steer_hook(list(feats)))] if feats else []
    for h in hooks:
        _MODEL.add_hook(*h)
    try:
        out = _MODEL.generate(toks, max_new_tokens=max_new_tokens, temperature=temperature,
                              do_sample=temperature > 0, verbose=False)
    finally:
        _MODEL.reset_hooks()
    return _MODEL.tokenizer.decode(out[0][toks.shape[1]:], skip_special_tokens=True).strip()


@torch.no_grad()
def steer_chat(chat, feats=(), max_new_tokens=60, temperature=0.7, seed=16, capture=False):
    """Multi-turn variant of steer(): takes a full chat message list [{'role','content'},...] instead
    of a single prompt. Returns (text, acts). With capture=True, acts = {state: mean SAE feature
    activation over the generated turn's token positions} for EVERY feature of the loaded model —
    the mechanistic readout. Steering and capture are independent, so a receiver turn is captured
    with feats=[] (hook off). The capture hook is registered after the steering hook, so on steered
    turns it sees the post-steering residual (what downstream layers actually see)."""
    if _MODEL is None:
        raise RuntimeError("call steer.load(model_key) first")
    torch.manual_seed(seed)
    prompt_str = _MODEL.tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    toks = _MODEL.to_tokens(prompt_str, prepend_bos=False)
    grabbed = []

    def grab(resid, hook):
        grabbed.append(resid[:, -1:, :].detach())   # kv-cache generation: one new position per call
        return resid

    if feats:
        _MODEL.add_hook(_HOOK, _steer_hook(list(feats)))
    if capture:
        _MODEL.add_hook(_HOOK, grab)
    try:
        out = _MODEL.generate(toks, max_new_tokens=max_new_tokens, temperature=temperature,
                              do_sample=temperature > 0, verbose=False)
    finally:
        _MODEL.reset_hooks()
    text = _MODEL.tokenizer.decode(out[0][toks.shape[1]:], skip_special_tokens=True).strip()
    acts = None
    if capture and len(grabbed) > 1:
        # grabbed[0] is the last prompt position (full-prompt forward); the rest are generated positions
        resid = torch.cat(grabbed[1:], dim=1).to(_SAE.W_enc.dtype)
        a = _SAE.encode(resid)                       # [1, T, d_sae]
        acts = {st: float(a[0, :, fi].mean()) for st, fi in _CFG["features"].items()}
    return text, acts


def feats_for(state, coeff_override=None):
    """Steering feats for a palette state using the loaded config; [] for 'neutral'."""
    if state == "neutral":
        return []
    idx = _CFG["features"][state]
    coeff = coeff_override if coeff_override is not None else _CFG["coeffs"][state]
    return [(idx, coeff)]


def cfg():
    return _CFG
