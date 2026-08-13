# Prior-art sweep — contagion study (run Aug 9, 2026)

Sweep across arXiv / OpenReview / Semantic Scholar / transformer-circuits / Apart pages /
LessWrong-adjacent, ten search angles. The two highest-stakes citations were independently
re-verified against arXiv abstracts (marked ✓); the rest are as reported by the sweep — spot-check
any before quoting numbers from them.

## VERDICT: PARTIALLY SCOOPED — narrowly; the core wedge survives with reframing.

- (ii) "mechanistic readout of a receiver's caught, steering-originated state" has a precedent:
  **Subliminal Steering ✓ (arXiv:2604.25783, Apr 2026)** — steered teacher's bias vector re-encoded
  in a student's hidden states. BUT: channel = fine-tuning on generated data (not in-context
  conversation), state = non-affective preference, no turn dynamics / persistence / controls.
- The headline phrase "emotional contagion among LLM agents" is taken: **Durupinar
  (arXiv:2607.25140, Jul 2026)** — prompted, behavioral, text-only crowd simulation.
- **WHAT REMAINS OPEN (our defensible claim):** steering-as-carrier of *affect*, transmitted
  *in-context through ordinary conversation text* (no weight updates), with turn-by-turn
  activation-level readout of the unsteered receiver, a content-matched mood-vs-topic control, and
  the dynamics hypotheses (negativity bias, persistence, report-vs-deflect). No found work does
  this combination.
- FRAMING RULE: never claim "first steering-state transfer" or bare "emotional contagion in LLM
  agents". Say: **"in-context affective contagion with a mechanistic receiver readout."** Title
  must carry the mechanistic qualifier.

## Closest works

(a) steering induces the state · (b) receiver measured at activation level · (c) content-matched
control · (d) affect specifically

| Work | What it does | a | b | c | d |
|---|---|---|---|---|---|
| Subliminal Steering ✓ 2604.25783 | steered teacher → student inherits bias + the vector itself, via fine-tune | YES | YES (FT channel) | ~ | no |
| Durupinar 2607.25140 | emergent emotional contagion, LLM crowd sim, prompted | no | no | no | YES |
| Anthropic emotion concepts 2604.07729 | 171 emotion directions in Sonnet 4.5, causal on behavior; single model | single | self only | no | YES |
| E-STEER 2604.00005 | SAE emotion steering (Qwen3-8B) alters agent tasks; no agent-agent | YES | no | no | YES |
| Misalignment contagion (IBM) 2605.02751 | anti-social spread in gameplay; "steering" = prompt-level | no | no | no | no |
| Whether, Not Which 2603.22295 | probing/patching: affect reception vs categorization dissociable | no | partial | ~ | YES |
| Quantitative introspection 2603.18893 | probe-defined emotive states across 10-turn convs + self-report coupling | same-model | same-model | no | YES |
| Anxiety induction 2510.06222 | prompted trauma narratives degrade agent decisions | no | no | no | YES |
| Dark-trait subspace steering 2603.18085 | steered "dark" models in human-AI crisis chats, behavioral | YES | no | no | ~ |
| Latent MAS attack 2605.28214 | latent injections across inter-agent KV handoffs | inj. | by design | no | no |
| Decoding Emotion in the Deep 2510.04064 | text-induced emotion persists in hidden states 100s of tokens | no | partial/self | no | YES |
| Literary primitives ✓ 2605.18808 | SAE affect features in llama-3.1-8b + **gemma-2-9b-it** (23/27 emotions) | no | no | no | YES |

Behavioral-only extras if space: EvoEmo 2509.04310, emotion diffusion 2512.21138, Sentipolis
2510.13195. Apart AI-Manipulation winners: nothing on affect contagion; no Digital Minds
submissions exist yet.

## Framing landmines (pre-empt in the report)

1. **Anthropic 2604.07729** — cite in sentence one of the mechanistic paragraph; position as
   "single-model; we make it dyadic."
2. **Subliminal Steering 2604.25783** (+ parent: subliminal learning, Cloud et al. 2507.14805) —
   THE gotcha citation. Pre-empt: fine-tuning channel vs in-context channel; preference vs affect.
3. **Durupinar 2607.25140** — owns the bare phrase; qualify the title.
4. **IBM 2605.02751** — title collision ("contagion"+"steering"); one clause: theirs is prompt-level.
5. **KV-CACHE CONTAMINATION (the mech-interp judge's first attack, cf. 2606.11386 / 2607.09156):**
   if carrier tokens were cached with the hook active and reused in the receiver's forward pass,
   the steering direction leaks straight into the receiver's activations — a trivially positive
   fake "contagion". **Our scaffold already avoids this structurally:** every turn is a fresh
   `generate()` from re-tokenized transcript text with hooks reset between calls, so the receiver
   readout comes from a clean hook-off re-encode. STATE THIS PROMINENTLY in the methods (it's a
   design feature, not an accident — say so).
6. **2603.18893** — anticipates report-vs-deflect coupling; cite when motivating text-vs-internals.
7. **Negativity bias grounding** — cite 2605.05653 (asymmetric valence in LLMs) + Rozin & Royzman
   2001 so H1 reads theory-driven.
8. **2605.18808 ✓** — VERIFIED: maps SAE affect features in our exact model (gemma-2-9b-it) but has
   NO deflection/denial/disclosure-gate findings (sweep's one-liner overstated this; abstract
   confirms it's about *producing* literary affect). Foundation-study claims unaffected — but cite
   it in the foundation section (same model + feature family).

## Ready-to-paste Related Work & Novelty paragraph

> Emotion in LLM systems has been studied along two disjoint tracks. Behaviorally, multi-agent work
> shows that states spread through text interaction: emergent emotional contagion in LLM crowd
> simulations (arXiv:2607.25140), tactical affective feedback loops in negotiation
> (arXiv:2509.04310), misalignment contagion in gameplay (arXiv:2605.02751), and infectious
> jailbreaks (arXiv:2402.08567). All induce states by prompting and measure only text.
> Mechanistically, single-model work shows emotions are linear, causal, steerable directions:
> emotion-concept vectors that shape misaligned behavior in Claude (arXiv:2604.07729),
> representation-level emotion steering of task agents (arXiv:2604.00005), probes showing affect
> reception (arXiv:2603.22295) and persistence over hundreds of tokens (arXiv:2510.04064), and
> probe–self-report coupling across conversation (arXiv:2603.18893). No prior work crosses the
> dyad: none uses activation steering as the causal source of affect in one agent and reads out a
> second, unsteered agent's caught state from its own activations. The nearest precedent,
> subliminal steering (arXiv:2604.25783), shows a steered teacher's bias vector re-encoded in a
> student's hidden states — but via fine-tuning on generated data, for a non-affective preference,
> with no conversational dynamics. We close this gap with turn-gated SAE-feature steering
> (Gemma Scope) in a two-agent dialogue, a projection readout of the receiver's residual stream,
> and a content-matched prompted-but-unsteered control that separates transmitted mood from
> discussed topic.
