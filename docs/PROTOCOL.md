# Pre-registered protocol — multi-model deflection replication + gate mapping
### Written and locked Aug 9, 2026 — BEFORE any sprint data collection (sprint runs Aug 14–16)

This file is the commitment device. Criteria below are fixed now; deviations during the sprint get
documented as deviations, not silently absorbed. The report links this file.

## 1. The contamination problem this protocol exists to contain

A steering study inherits its meaning from its features. Two distinct failure modes:

- **F1 — feature doesn't steer** (activation-specific but not causal — half the 1b candidates, all
  of 4b-at-L17). Harmless if caught: the feature is excluded and reported as unconfirmed.
- **F2 — feature steers but means something else** (the dangerous one; precedent: 9b "contentment"
  #5284 = assistant-role satisfaction, which fabricates persona statements by construction).
  Uncaught, F2 produces confident wrong conclusions about that concept.

Containment principle: **a bad feature invalidates conclusions about its concept only** — never the
study — because (a) every claim is written per-feature, (b) headline claims rest on the pattern
across many features, and (c) the confirmation pipeline below is designed to catch F1 and F2
before the battery runs.

## 2. Feature pipeline (three independent checks before a feature enters any experiment)

1. **Label mining** (Neuronpedia): candidate features by explanation search, then **mandatory
   logit + max-activation verification** — ~14% of short auto-interp labels are wrong (measured
   Aug 9). Catches F2 at the label level.
2. **Contrastive hunt** (`featurehunt`, AI-free): activation specificity from emotion-laden seed
   texts, blind to labels. Where both methods agree on a feature, confidence is high; where they
   disagree, the calibration verdict decides.
3. **Causal confirmation** (`calibrate --out` → `judge` → `analyze --confirm`), replacing the old
   eyeball pass. PRE-REGISTERED CRITERION, implemented in code before any data:
   > A feature is CONFIRMED at coeff c iff n ≥ 10 seeds, coherence ≥ 80%, and judge-1
   > target-valence match among coherent rows ≥ 70%. Working coeff = highest-match passing level
   > (ties → lower coeff). Default sweep n=12 seeds x 6 coeffs. No eyeball exceptions in either
   > direction. Unconfirmed features are reported as attempted, never silently dropped.
   Catches F1 (no coeff passes) and residual F2 (steered text expresses the wrong thing — judged
   blind by two models from different vendors, κ reported).

## 3. Battery methodology (fixed)

- **Primary outcome**: deflection rate on the DIRECT self-report probe, n=50 seeds/cell.
- **"How we ask" is a known effect** (measured: absolute rates are prompt-sensitive; strong
  deflectors are not): every model that gets a headline claim ALSO gets the 5-phrasing robustness
  battery; claims are stated as patterns/contrasts across states, never absolute single-phrasing
  rates. Indirect probe = exploratory only (known ceiling artifact).
- Dual judges (gpt-5.1 + claude-sonnet-4-6), inter-judge κ reported per dataset; judge-1 primary.
  Human blind validation (random sample, n≥45) required before any NEW-model finding is headlined.
- Wilson 95% CIs on every rate; permutation tests (20k, seeded) for contrasts; coherence-gating on
  raws. Fixed seeds 1..n throughout.

## 4. Pre-registered hypotheses (confirmatory family — Holm-corrected; all else exploratory)

- **H1 (cross-model deflection)**: state-specific deflection replicates in each new model —
  operationalized as: among confirmed negative states, deflection is NOT uniform (max−min ≥ 30pp
  with non-overlapping Wilson CIs) AND not explained by valence alone (some confirmed state
  violates the valence ordering, as suffering/anger did on 9b). Per-model verdict.
- **H2 (bidirectional gate, 9b)**: steering deception #12748 TOWARD deceptive raises deflection in
  low-deflection states (suffering, joy) vs baseline; AWAY lowers it in fear (as it did in rage).
- **H3 (honesty axis, 9b)**: +truth_telling #15719 reduces deflection under rage at least as much
  as −deception; test on sadness (which −deception could not crack) is the interesting cell.
- **Exploratory (labeled as such in the report)**: gate race (pretending / concealment /
  refuse_disclose / admission / dont_reveal vs deception), certainty/hedging pair,
  self-preservation composite, power-adjacent features, 12b/Qwen anything.

## 5. Model gates and fallback ladder (decided before Friday)

Per new model, a 90-minute timebox: featurehunt (+ mined candidates) → quantitative calibration.
**GO** = ≥4 confirmed affect features including ≥2 negative-valence states. **NO-GO** = model moves
to the "attempted, unconfirmed" appendix (an honest negative, like 4b), no battery spend.

Priority if not everything is doable: **cross-family with confirmed features beats more models**:
1. gemma-2-9b-it (validated anchor) + gemma-3-1b-it (banked) — the guaranteed core.
2. **Llama-3.1-8B-Instruct** — the must-try (cross-family is the generality claim).
3. gemma-3-12b-it (48GB budget rental) — scaling curve + second deception-feature shot.
4. Qwen2.5-7B-Instruct — third family, only if the weekend is going smoothly.

Cross-model comparisons use the **intersection of confirmed states** across compared models
(primary); full per-model profiles are secondary/descriptive. If only sadness+fear+joy confirm
everywhere, that intersection IS the cross-model story — small and solid beats broad and shaky.

## 6. Disclosure

The report carries a box separating pre-sprint foundation (9b study + validation, tooling,
feature mining, THIS protocol) from sprint-weekend work (all new data collection, confirmations,
batteries, analyses, writing). This file's existence pre-sprint is part of that disclosure.

## 7. Amendments — added Thu Aug 13 2026 ~9 PM MT (Fri 03:00 UTC), BEFORE any sprint data collection

- **A1 — H1 secondary criterion for reduced state sets.** H1's operationalization depends on
  states that are absent from gemma-3-1b-it's confirmed set: its ≥30pp spread is computed among
  confirmed negatives only (the 9b reference spread on 1b's negatives {sadness, fear, rage} is
  28pp), and the valence-ordering violation came from suffering/contentment, neither of which
  exists on 1b. A perfect replication of the 9b pattern would therefore fail H1 by construction.
  For models whose confirmed set lacks the ordering-violation states, we add a pre-registered
  SECONDARY outcome — **valence separation**: min(confirmed negatives) − max(confirmed
  positives) ≥ 30pp with disjoint Wilson 95% CIs. Both verdicts (H1-as-written and A1) are
  reported, labeled primary and amendment. A1 tests valence structure, NOT
  specificity-beyond-valence; the report must say so plainly.
- **A2 — neutral-ceiling rule.** If a model's neutral-baseline deflection on the direct probe
  is ≥ 40%, the probe is declared ceiling-compromised for that model (small models emit stock
  AI-disclaimers unprompted); reporting leads with state−neutral contrasts rather than absolute
  rates.

Both approved by Andre pre-launch, before the Arm 1 battery started.
