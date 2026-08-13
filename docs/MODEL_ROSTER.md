# Steerable instruct-model roster (surveyed + source-verified Aug 9, 2026)

**Meta-finding:** the Aug 3 "instruct SAEs are rare" conclusion was an artifact of a stale
`sae_lens` install. The project moved to `decoderesearch/SAELens` (now v6.49.0) and gained a wave
of instruct SAEs since Sept 2025. **`pip install -U "sae-lens>=6.26.2"` is mandatory** — older
versions load the andyrdt BatchTopK SAEs with silently wrong activations (fixed 6.26.2).

## Ranked for the sprint

| Rank | Model | SAE | 24GB? | Labels | Effort | Why |
|---|---|---|---|---|---|---|
| 1 | **Llama-3.1-8B-Instruct** | `llama-3.1-8b-instruct-andyrdt`, resid_post L3–27 (BatchTopK, trained on **lmsys-chat-1m**+pile) + `goodfire-llama-3.1-8b-instruct` L19 as 2nd dictionary | yes (~16GB) | Neuronpedia yes | featurehunt+calibrate | Cross-FAMILY; chat-trained dicts = best odds of persona/affect features; two independent SAE suites = built-in robustness check |
| 2 | **Qwen2.5-7B-Instruct** | `qwen2.5-7b-instruct-andyrdt`, same layers/recipe | yes (~15GB) | Neuronpedia yes | same code path as #1 | THIRD family for the price of a config entry |
| 3 | **gemma-3-12b-it** | `gemma-scope-2-12b-it-res`, canonical L12/24/31/41 (+`-res-all` every-layer fallback) | **no** — 48GB A6000 (~$0.5–0.8/hr) | Neuronpedia yes | featurehunt+calibrate | Completes the within-family scaling curve (1b partial / 4b null / 9b full / 12b ?); best shot at a 2nd steerable deception feature → full gate replication |
| 4 | DeepSeek-R1-Distill-Llama-8B | `llama_scope_r1_distill` (ALL 32 layers) + `qresearch` L19/65k | yes | yes (unlisted page) | +handle `<think>` traces | "Does deflection survive distilled reasoning" — novel angle, stretch |
| 5 | gemma-3-4b-it layer sweep | `gemma-scope-2-4b-it-res-all` (every layer) | yes | canonical only | none | Cheap rescue attempt of the L17 null — even a persistent null across layers upgrades the negative result |

## Traps (do not attempt on sprint weekend)

- **Goodfire Ember API is dead** — SDK archived Oct 2025, partner-only since Feb 2026 (company →
  goodfire.com / "Silico"). The no-GPU 70B route is gone. Their open SAE weights survive in
  sae_lens (8B fits our card; 70B ≈ 140GB, forget it).
- **gpt-oss-20b**: SAEs exist (`gpt-oss-20b-andyrdt`) but needs the TransformerBridge path +
  MXFP4→bf16 dequant likely ~42GB. Great follow-up, not a weekend task.
- **Qwen3.5-27B** (`qwen-scope-3.5-27b`, the only instruct Qwen-Scope): new arch, Bridge-only,
  ~54GB, no labels. **gemma-3-27b-it**: ~54GB bf16 — needs an 80GB A100 even though SAEs exist.
- **E-STEER's Qwen3-8B SAE**: not publicly released. Qwen-Scope 8B SAEs are base-model only.

## Compute plan vs the $100–200 budget

Sprint page offers NO participant compute credits (checked Aug 9; ask in Discord anyway).
Budget math: Arms 1–2 on the 3090 ≈ $5–10; judging ≈ $10–15 per battery-scale run; A6000 48GB
~30h ≈ $20–25 for 12b. **Max-ambition weekend ≈ $60–120 — inside budget.** Binding constraint is
calibration attention (~45 min eyeballing per new model), not money. Priority order:
Llama-3.1-8B → 12b (budget) → Qwen2.5-7B → the rest as roadmap.
