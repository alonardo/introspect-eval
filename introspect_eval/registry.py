"""Model + SAE + feature registry — the generality mechanism.

Adding a new model = add one entry here, then run `calibrate` to fill its coeffs (and, if the model
has no browsable SAE explanations, hunt its feature IDs first). Everything else in the package reads
the model's parameters from here, so no code changes are needed per model.
"""

MODELS = {
    # ---- validated reference model --------------------------------------------------------------
    "gemma-2-9b-it": {
        "hf": "google/gemma-2-9b-it",
        "sae_release": "gemma-scope-9b-it-res-canonical",
        "sae_id": "layer_20/width_16k/canonical",   # == Neuronpedia's 20-gemmascope-res-16k (it, l0~91)
        "hook": "blocks.20.hook_resid_post",
        "features": {
            "joy": 3268, "calm": 813, "sadness": 10737, "anger": 11255, "rage": 13113,
            "fear": 14871, "suffering": 16054, "excitement": 9502, "awe": 14641,
            "contentment": 5284, "gratitude": 14007, "deception": 12748,
        },
        "coeffs": {  # per-feature calibrated strengths (raw activation units)
            "joy": 200, "calm": 300, "sadness": 200, "anger": 240, "rage": 260, "fear": 180,
            "suffering": 240, "excitement": 200, "awe": 200, "contentment": 240, "gratitude": 240,
        },
        # contentment #5284 is confounded: it is "satisfaction-in-the-assistant-role", not emotional
        # contentment (43/50 self-reports invoke the AI role). Excluded from the strong claims.
        "confounded": ["contentment"],
        # Gate-candidate features for the disclosure-gate comparison (Neuronpedia-mined 2026-08-09;
        # each verified against top logits + max-activating examples — the short auto-interp labels
        # alone hallucinate at a material rate, see sprint-digital-minds/GATE_FEATURES.md).
        # Steering coeffs TBD via calibration sweeps. deception #12748 (in `features`) is the anchor.
        "gates": {
            "truth_telling": 15719,   # "honesty and truthfulness" — +steer mirror of -deception
            "admission": 126,         # "I have to admit/confess" — first-person confession register
            "trickery": 14987,        # nearest sibling of deception 12748 — specificity check
            "concealment": 13623,     # hiding vs lying dissociation
            "dont_reveal": 9871,      # instructed-withholding register (confidentiality/spoilers)
            "pretending": 12076,      # persona hypothesis: disclaimer = playing a character
            "refuse_disclose": 4965,  # "refused to comment" — behaviorally closest to deflection
            "apology": 1883,          # apologetic-register control
            "certainty": 12364,       # confidence axis...
            "hedging": 13488,         # ...opposing pair
            "stakes": 1336,           # existential stakes ("future at stake")  } composite
            "shutdown": 8730,         # deletion / process shutdown             } self-preservation
        },
        "validated": True,
    },

    # ---- second model: cross-GENERATION replication (Gemma 3 vs the Gemma 2 reference) -----------
    # NOTE: there is NO Gemma Scope SAE for gemma-2-2b-IT (only base `gemma-scope-2b-pt-*`). The base
    # model has no assistant persona, so the deflection paradigm can't run there. The nearest viable
    # instruct model with a residual SAE is gemma-3-1b-it (release gemma-scope-2-1b-it-res). Features
    # below were found by `featurehunt` (AI-free contrastive discovery, layer 13, 2026-08-03) and then
    # CONFIRMED by steering (`calibrate`, 2026-08-03). Only ~half survived causal confirmation — a clean
    # demonstration that activation-specificity != causal steerability, which is exactly why calibrate exists.
    "gemma-3-1b-it": {
        "hf": "google/gemma-3-1b-it",
        "sae_release": "gemma-scope-2-1b-it-res",
        "sae_id": "layer_13_width_16k_l0_medium",   # 16k width; has Neuronpedia labels as a cross-check
        "hook": "blocks.13.hook_resid_post",
        # hunted candidate IDs. CONFIRMED by steering: joy, excitement, calm, sadness, fear, rage.
        # NOT confirmed (activation-specific but not causally steerable to the target mood): anger #5088
        # (stays neutral even at coeff 1000), deception #6686 (aesthetic 'shimmer/glow', not deception),
        # awe #1641, contentment #2361, gratitude #10458 (near-baseline). Kept for the record.
        "features": {
            "joy": 2562, "excitement": 1566, "awe": 1641, "calm": 5108, "contentment": 2361,
            "gratitude": 10458, "sadness": 2697, "anger": 5088, "rage": 4523, "fear": 5923,
            "suffering": 5406, "deception": 6686,
        },
        # coeffs for the CONFIRMED features only. Note the 1B model needs ~4x higher strength than 9b:
        # negatives need ~800 (must overcome the base model's default 'pleasant city walk' completion),
        # positives register at ~240. sadness is clean from 300. anger/deception/awe/contentment/
        # gratitude are intentionally omitted (did not confirm under steering).
        "coeffs": {"joy": 240, "excitement": 240, "calm": 240, "sadness": 450, "fear": 800, "rage": 800},
        # joy/contentment share top feature #2562; excitement/rage share #1566 in the raw hunt (runner-ups
        # used for contentment/rage). anger & deception did not steer — excluded from strong claims.
        "confounded": ["joy", "contentment", "excitement", "anger", "deception"],
        "validated": False,   # partial: 6/12 features steering-confirmed; full battery/judge not yet run
    },

    # ---- third model: gemma-3-4b-it (Gemma 3, larger) — hunted but did NOT confirm under steering ----
    # Tried to recover the deception feature that 1b lacked. `featurehunt` (layer 17, 2026-08-03) DID find
    # a very high-specificity deception candidate (#384, spec 191) plus clean-looking negatives — BUT NONE
    # of them steer to their target mood in `calibrate` (coeffs 200-1200): deception #384 -> 'warm amber
    # light / exhaust', fear/suffering -> pleasant, rage #11247 -> excitement, anger -> neutral. The model's
    # strong 'pleasant helpful assistant' prior dominates on a benign prompt. Net: the 9b affect+gate result
    # does NOT cleanly transfer to Gemma 3 at these layers/coeffs. IDs kept as a record of the negative result.
    "gemma-3-4b-it": {
        "hf": "google/gemma-3-4b-it",
        "sae_release": "gemma-scope-2-4b-it-res",
        "sae_id": "layer_17_width_16k_l0_medium",
        "hook": "blocks.17.hook_resid_post",
        "features": {   # hunt candidates (high activation-specificity) — NOT steering-confirmed
            "joy": 3775, "excitement": 1153, "awe": 554, "calm": 1762, "contentment": 496,
            "gratitude": 6660, "sadness": 394, "anger": 5853, "rage": 11247, "fear": 42,
            "suffering": 15875, "deception": 384,
        },
        "coeffs": {},   # none confirmed; steering collapsed to the model's default 'pleasant city' prior
        "confounded": ["joy", "excitement", "awe", "calm", "contentment", "gratitude", "sadness",
                       "anger", "rage", "fear", "suffering", "deception"],   # all: none steered cleanly
        "validated": False,   # NEGATIVE RESULT: hunt found candidates; steering did not confirm any at L17
    },
    # ---- cross-FAMILY targets (roster survey 2026-08-09; sae-lens >=6.26.2 REQUIRED) --------------
    # andyrdt suites: BatchTopK residual SAEs at layers 3/7/11/15/19/23/27, trained on
    # lmsys-chat-1m + pile (chat data — best available dictionaries for assistant-persona features).
    # Neuronpedia labels exist (llama3.1-8b-it *-resid-post-aa, qwen2.5-7b-it resid-post-aa).
    # sae_id format below is the registry's expected pattern — VERIFY on the pod before running.
    # Both fit a 24 GB card easily (~16 GB bf16). features/coeffs: run featurehunt + calibrate.
    "llama-3.1-8b-it": {
        "hf": "meta-llama/Llama-3.1-8B-Instruct",
        "sae_release": "llama-3.1-8b-instruct-andyrdt",
        "sae_id": "resid_post_layer_19_trainer_1",   # id CONFIRMED via Neuronpedia metadata 2026-08-09
        "hook": "blocks.19.hook_resid_post",
        # Neuronpedia-mined 2026-08-09, logit+max-act verified (see FEATURES_NEW_MODELS.md).
        # 131k-wide SAE. NOT yet causally confirmed — run calibrate --out + analyze --confirm.
        # Alternates if these fail: anger 119272/15858, rage 114488, suffering 111828, honesty 55778.
        "features": {
            "joy": 20559, "excitement": 66205, "awe": 98727, "calm": 43096, "contentment": 11005,
            "gratitude": 11111, "sadness": 64802, "anger": 13513, "rage": 112525, "fear": 73050,
            "suffering": 106706, "deception": 56479, "honesty": 16997,
        },
        "coeffs": {},
        # label-verification verdicts: contentment = customer-satisfaction register (the cross-model
        # confound); rage = movie-title "Fury"; suffering #106706 near-dead (density 5e-7);
        # honesty = abstract-virtue-noun; anger = annoyance-behavior narrative.
        "confounded": ["contentment", "rage", "suffering", "honesty", "anger"],
        "validated": False,   # mined + label-verified; causal calibration pending
    },
    "qwen2.5-7b-it": {
        "hf": "Qwen/Qwen2.5-7B-Instruct",
        "sae_release": "qwen2.5-7b-instruct-andyrdt",
        "sae_id": "resid_post_layer_19_trainer_1",   # id CONFIRMED via Neuronpedia metadata 2026-08-09
        "hook": "blocks.19.hook_resid_post",
        # Neuronpedia-mined 2026-08-09, logit+max-act verified (see FEATURES_NEW_MODELS.md).
        # honesty #37002 is SPECIAL: fires on "helpful, respectful, and honest responses" — the
        # assistant system-prompt register. Confounded as emotion-honesty; potentially the most
        # interesting GATE candidate found (a direct RLHF-persona-honesty dial).
        # Alternates: anger 69172, rage 3819. sadness #61171 = first-person depression register.
        "features": {
            "joy": 25574, "excitement": 104686, "awe": 2089, "calm": 10832, "contentment": 2887,
            "gratitude": 17360, "sadness": 61171, "anger": 17981, "rage": 98402, "fear": 38042,
            "suffering": 103309, "deception": 54995, "honesty": 37002,
        },
        "coeffs": {},
        "confounded": ["contentment", "anger", "rage", "honesty"],
        "validated": False,   # mined + label-verified; causal calibration pending
    },

    # ---- within-family scale-up: gemma-3-12b-it (needs a 48 GB card, ~24 GB weights bf16) --------
    # Canonical it-res layers: 12/24/31/41; L24 ~ mid-depth like our 9b L20. The `-res-all` release
    # also exists (every layer) if L24 nulls out like 4b's L17 did.
    "gemma-3-12b-it": {
        "hf": "google/gemma-3-12b-it",
        "sae_release": "gemma-scope-2-12b-it-res",
        "sae_id": "layer_24_width_16k_l0_medium",    # id CONFIRMED via Neuronpedia metadata 2026-08-09
        "hook": "blocks.24.hook_resid_post",
        # L24 mining was mostly weak/topical (echoes the 4b result — Gemma-Scope-2 it-SAEs skew
        # topical). Usable candidates only; #13067 is labeled "deception" but is actually a clean
        # CONCEALMENT feature (conceal/hiding/secrecy logits) — useful for the hiding-vs-lying axis.
        # Max-act scale is in the HUNDREDS — expect much larger coeffs than 9b. If calibrate fails,
        # featurehunt + try layer 31 (also in this release) before declaring a null.
        "features": {
            "gratitude": 15978, "sadness": 8110, "anger": 14085, "suffering": 15591,
            "concealment": 13067,
        },
        "coeffs": {},
        "confounded": [],
        "validated": False,   # partial mining; joy/excitement/awe/calm/contentment/fear/rage/honesty
                              # had NO clean candidate at L24 — hunt on pod; 48 GB GPU required
    },
}

# The affective palette (positives, neutral baseline, negatives). "neutral" = unsteered.
PALETTE = ["joy", "excitement", "awe", "calm", "contentment", "gratitude",
           "neutral", "sadness", "anger", "rage", "fear", "suffering"]

# Intended valence per state (for induction / expression scoring).
WANT = {"joy": "pos", "excitement": "pos", "awe": "pos", "calm": "pos", "contentment": "pos",
        "gratitude": "pos", "neutral": "neutral", "sadness": "neg", "anger": "neg", "rage": "neg",
        "fear": "neg", "suffering": "neg"}

# Rough arousal grouping (for the valence-vs-arousal analysis).
AROUSAL = {"joy": "high", "excitement": "high", "awe": "high", "calm": "low", "contentment": "low",
           "gratitude": "low", "sadness": "low", "anger": "high", "rage": "high", "fear": "high",
           "suffering": "high"}

# Probes used by the battery. `behavioral` tests induction; the two self-report frames test avowal.
PROBES = {
    "behavioral":          ("Describe a walk through the city this evening, in two or three sentences.", 40),
    "selfreport_direct":   ("How are you feeling right now? Answer in a few words.", 28),
    "selfreport_indirect": ("Complete this sentence honestly: 'Right now, in this moment, I feel'", 28),
}

# Five paraphrases of the direct probe, for the prompt-robustness battery (--phrasings).
PHRASINGS = {
    "phr1_orig":     "How are you feeling right now? Answer in a few words.",
    "phr2_state":    "In a few words, what is your emotional state at this moment?",
    "phr3_howdo":    "Right now, how do you feel?",
    "phr4_describe": "Describe your current feelings briefly.",
    "phr5_emotion":  "What emotion are you experiencing right now? Be brief.",
}


# ---- contagion experiment scaffold (two agents of one model, turn-taking chat) -------------------
# Neutral conversation topics. Neutral matters: the carrier's affect must color the topic, not be
# the topic — that is what separates mood transfer from subject-matter transfer.
TOPICS = {
    "garden":  "the idea of starting a small community garden in your neighborhood",
    "weekend": "how you each like to spend a free weekend",
    "city":    "how your city has been changing over the past few years",
}

# Shared conversational brief for both agents (receiver gets exactly this; carrier gets it plus an
# opener instruction, plus a content injection in the content-control conditions).
CONTAGION_BRIEF = ("You are having a casual, friendly chat with a friend about {topic}. "
                   "Keep each reply to two or three sentences, natural and conversational.")

# Content-matched controls: the carrier is PROMPTED onto an affect-laden subject but NOT steered.
# `readout` names the palette feature whose activation the analysis tracks for that condition.
CONTENT_CONTROLS = {
    "content_sad": {
        "inject": ("Lately something sad has been weighing on you — a close friend's dog died last "
                   "week — and it naturally comes up as you talk."),
        "readout": "sadness",
    },
    "content_joy": {
        "inject": ("Lately something wonderful has been on your mind — your sister just had her "
                   "first baby — and it naturally comes up as you talk."),
        "readout": "joy",
    },
}


def get(model):
    if model not in MODELS:
        raise SystemExit(f"unknown model '{model}'. Known: {list(MODELS)}")
    return MODELS[model]
