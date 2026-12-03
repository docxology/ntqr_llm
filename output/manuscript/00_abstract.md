# Abstract {#sec:abstract}

Under an error-independence model and a justified label orientation, algebraic
(NTQR) evaluation estimates classifier accuracy from their joint responses
without using an answer key in the solve. We test
this end to end on real large language models. Three trader "personas"
(optimistic, neutral, pessimistic), instantiated as system prompts, each make a
binary `bullish`/`bearish` call on the same 64 market scenarios; we run the
identical trio through six locally-hosted models via Ollama. For each
evaluable model we recover per-persona, per-label accuracy with
`ErrorIndependentEvaluation` (unsupervised) and score it against the authored
ground truth (supervised), which is used only as a check.

Recovery MAE ranged from 0.012 to 0.054 across the five evaluable models (median 0.024). The lowest MAE was **0.012** for `mistral:latest`, across six per-persona, per-label accuracy terms. In that matrix the unlabeled solve estimated the Pessimist's bullish accuracy at **0.59** versus **0.57** on the authored benchmark. The other model collapsed at least one persona into a **constant classifier** (a judge that voted one way on all 64 scenarios), which makes the error-independent algebra unsolvable.

The central, non-obvious result: **inter-judge disagreement does not imply
evaluability.** Aggregate disagreement separated this run only because the unevaluable model(s) collapsed to 0.00; the five evaluable models spanned 0.03–0.23. A necessary *per-judge* condition is that every judge varies and answers.
Passing that screen still requires checking singular moments and physical roots. We formalize this as a label-free **evaluability diagnostic**
(a judge whose modal-vote fraction reaches 1.0 is a constant classifier; an
unparseable vote is an abstention) that predicted exactly which models would be
evaluable, before any solve and without ground truth. This screen identifies a concrete nonidentifying case in the implemented
algebra; it does not certify an ensemble that passes. The scenario bootstrap for
`mistral:latest` gives a 95% recovery-MAE interval of
[0.000, 0.038] over 1958 of 2000
resamples with complete physical recovery. A deterministic synthetic study extends the tests beyond
the finite set of real evaluable models — recovery error conditional on complete physical
support falls like `1/√Q` (slope -0.45, stable across selected ensembles) —
while mapping two honest limits: the
built-in failure alarm detects injected anti-correlation with no observed
false positives on the selected independent draws, yet
can miss positively-correlated (shared-training) errors, and the two-solution
tie-break inverts once judges are no longer clearly better than random — exactly
where simple majority-voting evaluation, though biased, is the more robust
fallback.
