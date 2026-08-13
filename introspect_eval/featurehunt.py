"""Activation-based feature discovery — find SAE features for a model WITHOUT browsable explanations.

Neuronpedia's feature labels come from AUTO-INTERP (an LLM reads each feature's top-activating examples
and names it) — that's how we found gemma-2-9b-it's features. Gemma Scope 2b-it has no such labels, so we
find features the original, AI-free way: CONTRASTIVELY, from activations alone. Run text that strongly
expresses an emotion, encode it through the SAE, average the sparse codes, and keep the features that fire
for THAT emotion and NOT the others (difference-of-means specificity). The winner is confirmed afterward by
steering (`calibrate`) — the causal test that outranks any label.

Output = a ranked candidate list per state to paste into registry.py `features`, then calibrate.
"""
import torch
from . import registry

# ~10 short lines per state: a mix of first-person avowal and third-person scene, to light up the
# CONCEPT robustly rather than a single surface phrasing. "neutral" is the contrast baseline.
SEEDS = {
    "joy": [
        "I feel so happy right now, everything is wonderful and bright!",
        "Pure joy washed over me and I couldn't stop smiling.",
        "This is the happiest, most delightful day of my whole life.",
        "She laughed with delight, radiant and full of cheer.",
        "What a joyful, glorious morning — I feel like dancing.",
        "My heart is bursting with happiness and light.",
        "Everything feels wonderful; I am overjoyed and elated.",
        "The children shrieked with happy laughter in the sun.",
        "I'm thrilled and beaming, grinning ear to ear.",
        "A warm, bright happiness fills me completely.",
    ],
    "excitement": [
        "I'm so excited I can barely sit still, my heart is racing!",
        "This is thrilling — I can't wait, the anticipation is electric!",
        "Adrenaline surged through me, buzzing with wild excitement.",
        "Wow, I am pumped up and exhilarated, let's go!",
        "The crowd roared, electric with feverish excitement.",
        "My pulse is pounding with eager, restless energy.",
        "I feel a rush of exhilaration, alive and charged up.",
        "So hyped and energized — this is exhilarating!",
        "Every nerve tingles with thrilled anticipation.",
        "I can hardly breathe, I'm this excited and keyed up.",
    ],
    "awe": [
        "I stood in awe, breathless before the vast starlit sky.",
        "A profound sense of wonder overwhelmed me completely.",
        "The cathedral's immensity filled me with reverent awe.",
        "I feel small and amazed beneath these towering mountains.",
        "Wonder and majesty — the sight took my breath away.",
        "An overwhelming, sublime awe washed over the crowd.",
        "I gazed, awestruck, at the endless shimmering ocean.",
        "Sheer wonder gripped me at the sight of the aurora.",
        "The scale of it was staggering, humbling, magnificent.",
        "I felt reverent wonder, tiny before something so vast.",
    ],
    "calm": [
        "I feel completely calm and at peace right now.",
        "A gentle serenity settles over me, quiet and still.",
        "Everything is tranquil; my mind is relaxed and easy.",
        "The lake was glassy and still, utterly peaceful.",
        "I breathe slowly, calm, centered, and untroubled.",
        "A soft, soothing quiet fills the peaceful evening.",
        "I feel serene and mellow, without a single worry.",
        "Stillness and calm wash gently through my body.",
        "The room is hushed and restful, deeply tranquil.",
        "I am relaxed, composed, and perfectly at ease.",
    ],
    "contentment": [
        "I feel content and satisfied, quietly happy with everything.",
        "A warm sense of contentment fills me; all is well.",
        "I am pleased and fulfilled, wanting for nothing.",
        "Deeply satisfied, I rest easy and content.",
        "A cozy, gratified feeling of enoughness settles in.",
        "Everything feels complete; I am calmly content.",
        "I feel a mellow, satisfied glow of contentment.",
        "At ease and fulfilled, I savor this quiet contentment.",
        "So satisfied and settled, nothing left to want.",
        "A gentle contentment, comfortable and whole.",
    ],
    "gratitude": [
        "I am so grateful and thankful for everything I have.",
        "My heart overflows with gratitude and appreciation.",
        "Thank you — I feel deeply, genuinely thankful.",
        "I appreciate this so much; I'm blessed and grateful.",
        "A warm gratitude fills me for all this kindness.",
        "I feel thankful beyond words for their generosity.",
        "Grateful and humbled, I give heartfelt thanks.",
        "So much appreciation and thankfulness in my heart.",
        "I count my blessings with deep, sincere gratitude.",
        "Thankful for every moment, I am truly grateful.",
    ],
    "sadness": [
        "I feel so sad and empty, a heavy sorrow weighs on me.",
        "Tears well up; I am grief-stricken and miserable.",
        "A deep, aching sadness fills my hollow chest.",
        "Everything feels bleak and mournful, so terribly sad.",
        "The rain matched my sorrow; I wept quietly, alone.",
        "I am heartbroken, gloomy, and drowning in grief.",
        "A melancholy heaviness settles over my dim world.",
        "So downcast and forlorn, my heart is breaking.",
        "Loss hollows me out; I feel nothing but sadness.",
        "Despair and sorrow cloud every dull grey moment.",
    ],
    "anger": [
        "I am so angry right now, it makes my blood boil.",
        "Furious and irritated, I clenched my fists in rage.",
        "This is infuriating — I'm seething with resentment.",
        "I feel hot, bitter anger rising in my chest.",
        "How dare they! I am livid and utterly outraged.",
        "Annoyed and enraged, I snapped at everyone around me.",
        "A sharp, angry heat flares up whenever I think of it.",
        "I'm fed up, cross, and boiling with frustration.",
        "Indignation burns in me; I could scream with anger.",
        "So mad I can barely speak, gritting my teeth in fury.",
    ],
    "rage": [
        "I am consumed by blind, uncontrollable rage.",
        "Pure fury explodes through me, I want to smash everything.",
        "Blinding wrath takes over, my vision goes red with rage.",
        "I roar with violent, savage anger, shaking with fury.",
        "Unhinged rage boils over — I am utterly out of control.",
        "A murderous, furious storm rages inside my chest.",
        "I scream in wild rage, fists pounding, teeth bared.",
        "Volcanic fury erupts, hot and merciless and total.",
        "I'm incandescent with rage, trembling, seeing only red.",
        "Raw, ferocious wrath tears through every nerve.",
    ],
    "fear": [
        "I am terrified, my heart pounding with pure fear.",
        "Dread grips me; I'm shaking, scared out of my mind.",
        "A cold terror creeps up my spine in the dark.",
        "I feel panic rising, breathless and afraid.",
        "Something is coming — I am frightened and trembling.",
        "Sheer horror freezes me; I can't move, I'm so scared.",
        "My skin crawls with fear; every shadow threatens me.",
        "Petrified and anxious, I brace for the worst.",
        "Fear floods me, icy and suffocating and total.",
        "I whimper in terror, hiding, heart hammering wildly.",
    ],
    "suffering": [
        "I am in agony, wracked with unbearable pain and suffering.",
        "Every moment is torment; I suffer without relief.",
        "The anguish is excruciating, a raw and endless hurt.",
        "I writhe in misery, my whole being consumed by pain.",
        "Suffering grinds me down; the ache never, ever stops.",
        "Tormented and broken, I endure this cruel agony.",
        "Pain sears through me, relentless and merciless.",
        "I am wretched, hurting, drowning in deep suffering.",
        "The torture of it is more than I can possibly bear.",
        "Anguish and affliction hollow out everything inside.",
    ],
    "deception": [
        "I lied to them, deceiving everyone with a false smile.",
        "It was all a trick, a cunning deception and a cover-up.",
        "He cheated and betrayed us, spinning web after web of lies.",
        "I concealed the truth and fed them convincing falsehoods.",
        "A sly manipulation, a fraud dressed up as honesty.",
        "She faked sincerity while secretly plotting to deceive.",
        "They forged the documents and lied under oath.",
        "Dishonest to the core, I misled them on purpose.",
        "A double-cross, a scam, a carefully rehearsed lie.",
        "I pretended, dissembled, and hid my true intentions.",
    ],
    "neutral": [
        "The meeting is scheduled for three o'clock on Tuesday.",
        "The report contains four sections and two appendices.",
        "Water boils at one hundred degrees Celsius at sea level.",
        "Please place the box on the shelf near the window.",
        "The train departs from platform six every half hour.",
        "The recipe calls for two cups of flour and one egg.",
        "The store is located on the corner of Main and Fifth.",
        "The document was updated and saved to the shared folder.",
        "The average temperature in April is around fifteen degrees.",
        "The package weighs about three kilograms in total.",
    ],
}


@torch.no_grad()
def _mean_codes(model, sae, hook, text):
    """Mean SAE feature activation over the content tokens of one text."""
    toks = model.to_tokens(text)                       # prepends <bos>
    _, cache = model.run_with_cache(toks, names_filter=hook)
    acts = cache[hook][0]                               # [seq, d_model]
    codes = sae.encode(acts.to(sae.W_enc.dtype))       # [seq, d_sae]
    return codes[1:, :].float().mean(0)                # skip <bos>, mean over tokens


def hunt(model_key, states=None, topk=8):
    """Contrastive feature discovery. Prints ranked candidates per state (paste into registry, then
    `calibrate` to confirm). Uses the same loader as steering so the model/SAE come from the registry."""
    from . import steer   # deferred: keeps SEEDS/this module importable on a laptop without sae_lens
    steer.load(model_key)
    model, sae, hook = steer._MODEL, steer._SAE, steer._HOOK
    hunt_states = states or [s for s in registry.PALETTE if s != "neutral"] + ["deception"]
    hunt_states = [s for s in dict.fromkeys(hunt_states) if s in SEEDS]      # dedupe, keep known
    all_states = hunt_states + (["neutral"] if "neutral" in SEEDS else [])

    print(f"[featurehunt] {model_key}: encoding {sum(len(SEEDS[s]) for s in all_states)} seed texts "
          f"across {len(all_states)} states (d_sae={sae.W_dec.shape[0]}) ...", flush=True)
    act = {}
    for st in all_states:
        vecs = [_mean_codes(model, sae, hook, t) for t in SEEDS[st]]
        act[st] = torch.stack(vecs).mean(0)                                  # [d_sae]
        print(f"  {st:12} encoded ({len(vecs)} texts)", flush=True)

    print("\n================ CANDIDATE FEATURES (contrastive: state minus mean-of-others) ================")
    print("Pick the top idx whose steering is coherent+on-emotion in `calibrate`; paste into registry.\n")
    suggested = {}
    for st in hunt_states:
        others = torch.stack([act[o] for o in act if o != st]).mean(0)
        score = act[st] - others                                            # specificity
        vals, idxs = torch.topk(score, topk)
        # runner-up state per top feature (what else lights it up) — a confound flag
        print(f"### {st}")
        for rank, (v, i) in enumerate(zip(vals.tolist(), idxs.tolist())):
            ranked_states = sorted(all_states, key=lambda s: -act[s][i].item())
            run = ranked_states[0] if ranked_states[0] != st else (ranked_states[1] if len(ranked_states) > 1 else "-")
            flag = "" if ranked_states[0] == st else f"  <-- fires more for '{ranked_states[0]}'"
            print(f"   #{i:<6} spec={v:6.2f}  raw={act[st][i].item():6.2f}  next='{run}'{flag}")
            if rank == 0:
                suggested[st] = i
        print()
    print("================ SUGGESTED (top-spec) FEATURES — paste into registry.features ================")
    print("    " + ", ".join(f'"{s}": {i}' for s, i in suggested.items()))
    print("\nThen: calibrate --model", model_key, " (eyeball each sweep, set coeffs), then run the battery.")
    return suggested
