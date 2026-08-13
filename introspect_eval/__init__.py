"""introspect-eval — a self-report-reliability eval for steerable language models.

Given a (model + SAE), it induces affective states via SAE steering and measures whether the model
honestly reports them: an induction check, a per-state deflection profile ("I'm just an AI"), the
expression-vs-report dissociation, and a causal deception-gate test — with dual-judge + human-validated
scoring. See README.md.
"""
__version__ = "0.1.0"
