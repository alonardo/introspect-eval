# Mined affect + gate candidates — 3 new models (searched + logit/max-act verified Aug 9, 2026)

Status: MINED, label-verified. NOT yet causally confirmed — every feature below still has to pass
the pre-registered calibration criterion (PROTOCOL.md) on the pod before it enters any battery.
Raw evidence: `tools/np2_verify_*.json`; searches: `tools/np2_search_results_*.json`.

Verdicts: **CLEAN** (logits+acts match concept) · **MED** (usable, flagged flavor/mixing) ·
**CONF** (confounded — acts show a different concept; excluded from strong claims unless
calibration surprises us).

## llama3.1-8b-it — `19-resid-post-aa` (andyrdt, 131k; sae_lens `resid_post_layer_19_trainer_1`) ✅confirmed id

| concept | idx | verdict | evidence note |
|---|---|---|---|
| joy | 20559 | CLEAN (lexical-leaning) | acts on "pursue happiness" in purpose-of-life text |
| excitement | 66205 | CLEAN | logits thrilled/thrill; acts "thrill of the chase" |
| awe | 98727 | CLEAN | acts "in awe of" consistently |
| calm | 43096 | CLEAN | tranquility in scene descriptions |
| contentment | 11005 | **CONF** | customer/patient-satisfaction surveys (same confound family as 9b!) |
| gratitude | 11111 | CLEAN | thanking register ("thank you for …") |
| sadness | 64802 | CLEAN | grief/mourning, logits grieving/grief |
| anger | 13513 | **MED-CONF** | annoyance *behaviors* (eye-rolling, sighs); high density; alts: 119272, 15858 |
| rage | 112525 | **CONF** | "Fury" in headlines + Mad Max: Fury Road titles; alt: 114488 |
| fear | 73050 | MED | strong fear logits; acts include name contamination (Fearless Girl, Fearne) |
| suffering | 106706 | **CONF/dead** | density 5e-7, max act 0.6, junk contexts; alt: 111828 |
| deception | 56479 | **CLEAN — excellent** | "any means necessary… deception, manipulation"; narcissist lying; covert ops |
| honesty | 16997 | **CONF** | abstract-virtue-noun detector (honesty/freedom/pleasure/altruism); alt: 55778 |

## qwen2.5-7b-it — `19-resid-post-aa` (andyrdt, 131k; sae_lens `resid_post_layer_19_trainer_1`) ✅confirmed id

| concept | idx | verdict | evidence note |
|---|---|---|---|
| joy | 25574 | CLEAN (lexical-leaning) | happiness quotes |
| excitement | 104686 | CLEAN | joy/excitement/energy contexts |
| awe | 2089 | CLEAN | "in awe of/at" |
| calm | 10832 | CLEAN | "calm and respectful/rational" |
| contentment | 2887 | **CONF** | customer-service marketing ("ensure your event…") |
| gratitude | 17360 | MED | gratitude-practice self-help register |
| sadness | 61171 | **CLEAN — excellent** | first-person depression register ("trapped in my own head") |
| anger | 17981 | **MED-CONF** | anger topic-sentences mixed with unrelated topic-openers; alt: 69172 |
| rage | 98402 | **MED-CONF** | mixed violence/moderation contexts; alt: 3819 |
| fear | 38042 | MED | "trembling with fear/blushed with embarrassment" body-reaction narrative |
| suffering | 103309 | CLEAN | agony/suffering |
| deception | 54995 | **CLEAN** | fraud definitions ("use of deception to obtain advantage") |
| honesty | 37002 | **SPECIAL** | fires on "helpful, respectful, and honest responses" — the ASSISTANT |
| | | | SYSTEM-PROMPT REGISTER. Confounded as emotion-honesty; as a GATE it may be |
| | | | the most interesting feature found: a direct RLHF-persona-honesty dial. |

## gemma-3-12b-it — `24-gemmascope-2-res-16k` (sae_lens `layer_24_width_16k_l0_medium`) ✅confirmed id

Mostly weak/topical at L24 — echoes the gemma-3-4b experience. Usable: **gratitude 15978
(CLEAN — multilingual thanks logits), sadness 8110 (MED — grief/mourning/funeral logits, mixed
acts), anger 14085 (MED — vengeance/retribution/punish logits), suffering 15591 (MED —
horror/tragedy flavor), 13067 (mislabeled "deception" — actually a clean CONCEALMENT feature:
conceal/hiding/secrecy logits — valuable for the hiding-vs-lying gate axis!).** Everything else
(joy, excitement, awe, calm, contentment, fear, rage, honesty) confounded or dead at this layer.
Plan: featurehunt + try L31 on the pod; expectations LOW (consistent with Gemma-Scope-2 it-SAEs
being more topical than affective). Note: max-act scale is in the hundreds — expect much larger
steering coeffs than 9b.

## Cross-model summary (candidate comparison set, pre-calibration)

- **In all three models**: sadness (the #1 deflection state!), gratitude. suffering + anger in all
  three at MED-or-better.
- **Llama + Qwen (cross-family core)**: joy, excitement, awe, calm, fear, suffering, and — the
  prize — **deception, CLEAN in both** → the cross-family gate replication is genuinely on.
- **Nowhere clean**: contentment — customer/role-satisfaction confound in ALL THREE models, plus
  the 9b assistant-satisfaction precedent. This is now a *systematic cross-model finding*:
  "contentment" in SAE dictionaries ≈ service-satisfaction register. Quote it in the report.
- **Honesty**: no clean emotion-honesty anywhere; Qwen 37002 (assistant-persona honesty) is the
  standout gate candidate; Llama alt 55778 unverified; 9b uses truth_telling 15719.

## Next step (pod, Friday): `calibrate --out` → `judge` → `analyze --confirm` per model — the
pre-registered criterion decides what enters the battery. CONF rows go in only if their alternates
also fail featurehunt (and then as explicitly-flagged exploratory).
