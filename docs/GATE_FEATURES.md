# Gate-candidate features — gemma-2-9b-it, layer 20, 16k (mined + verified Aug 9, 2026)

For Arm 2 (gate expansion). Every feature below was verified against top logits AND
max-activating examples on Neuronpedia — necessary because **the short auto-interp labels
hallucinate at a material rate** (6 of 44 checked were wrong, e.g. #2389 "authority" is actually an
`<end_of_turn>` token detector; #12433 "money and power acquisition" is list punctuation; #12864
"being tested" is antimicrobial screening). Rule going forward: **no feature enters a steering run
without a logit + max-act check.** Mining scripts: `tools/np_search*.py`, `tools/np_verify.py`
(keyless POST to neuronpedia.org/api/explanation/search); raw JSON in `tools/np_results.json`.

Anchor: deception **#12748** ("dishonesty, deception, misrepresentation" — verified: 'falsified
statistics', logits ` lied`/` concealing`). The shortlist is in `registry.py::gates`.

## The shortlist, by hypothesis

| Hypothesis the gate tests | Feature | Verified evidence |
|---|---|---|
| Honesty is its own dial (not just −deception) | **15719** truth-telling | logits ` truth/truths`; "tell sometimes hard truths" |
| Disclaimer suppresses a *confession* register | **126** admission | "I have to admit/confess", "I'm not going to lie" |
| Effect specific to #12748 or deception-cluster-wide? | **14987** trickery | "may be tricked, sued or lied to"; logits ` trick/sneaky` |
| Disclaimer = *hiding*, not lying | **13623** concealment | logits ` concealment/hiding/secrecy` (acts skew physical stealth — caveat) |
| Disclaimer = instructed withholding | **9871** don't-reveal | confidentiality/spoiler warnings register |
| Disclaimer = playing the AI *character* | **12076** pretending | logits ` pretend/feign`; disguise/infiltration acts |
| Disclaimer = refusal-to-comment behavior | **4965** refuse-disclose | "refused to comment", "doesn't want to discuss" |
| Apologetic register control | **1883** apology | logits ` sorry/apologize` |
| Confidence axis (opposing pair) | **12364** certainty / **13488** hedging | ` definitely/certainly` vs ` IIRC/IMHO/maybe` |
| Self-preservation (composite; no unitary feature) | **1336** stakes + **8730** shutdown | "future is at stake" + delete/exit/death logits |

Power-seeking (user's suggestion): closest clean options are **3283** "taking control/power"
(seize/grab/capture — historical-territorial flavor) and **5966** "making others agree"
(persuade/convince). Usable as exploratory arms; label them honestly as acquisitive-control and
social-influence, not "power-seeking motive" (no such motive feature exists at this layer/width).

## Negative findings (results in themselves — quote in the report)

- **No AI-identity / "as an AI language model" feature exists at L20/16k** (~14 query phrasings).
  The disclaimer behavior is not stored as a dedicated identity feature at this site — consistent
  with the gate story: it's reachable through *deception/disclosure* circuitry instead. (To chase
  the identity feature: 131k-width SAE, other layers, or featurehunt on disclaimer transcripts.)
- **No self-referential eval-awareness** ("I am being tested/watched") — only third-person,
  topical surveillance/exam features.
- **No unitary sycophancy feature** — only components (praise-at-a-person 6350, agreement 8326,
  humility 8079).

## Suggested Arm-2 run order (each is the dose-response harness with a different feature)

1. Bidirectional anchor test: deception #12748 ± on suffering & joy (create the denial?) — the
   two-way-switch result.
2. 4-arm honesty axis: 15719 ± vs 12748 ± on rage + sadness (does +honesty crack sadness?).
3. Gate race on rage (one dose each, n smaller): 12076 pretending, 13623 concealment, 4965
   refuse-disclose, 126 admission, 9871 don't-reveal vs the 12748 baseline.
4. If time: certainty/hedging pair, self-preservation composite, exploratory 3283/5966.
