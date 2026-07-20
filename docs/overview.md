# kym — Overview

`kym` ("Know Your Mind") is a reusable, domain-agnostic probabilistic engine for
guessing and recommendation. Given a set of **objects** (dishes, jobs, diseases…) described by
probabilistic **attributes**, it asks the most informative question at each step, maintains a
soft belief over candidates, and learns from outcomes — without rigid rules and without breaking
when a user answers imperfectly.

This document is the entry point. Deeper detail lives in `architecture.md` (how it's built),
`roadmap.md` (what ships when), and `CLAUDE.md` (rules for working in the repo). Three earlier
design specs (`kym-architecture-spec.md`, `know-your-food-spec.md`,
`know-your-health-triage-spec.md`) are background/design history, not the canonical build docs.

## What it is (the three pillars, matured)

1. **Knowledge Base — a probabilistic map.** Objects × attributes, where each `(object,
   attribute)` cell holds not a single percentage but a **count vector** (a Dirichlet). The mean
   of the counts is the probability; the *total* of the counts is the confidence. This is the one
   change that makes everything else work: confidence is first-class, not discarded.

2. **The engine — smart questions + soft guessing.** It selects the next question by expected
   **information gain**, and updates belief with **soft evidence**: a wrong or hedged answer only
   reweights candidates, never deletes them, so the system recovers from mistakes.

3. **Continuous learning — additive, provenance-tracked.** Learning is *adding counts* to cells,
   each write tagged with its source and weight. New knowledge blends with old by accumulation
   (a moving average is the special case), confidence is preserved, and any source can be audited
   or retracted.

## The key architectural idea

The inference *math* is a swappable plug-in behind a thin seam (`InferenceKernel`); everything
around it is shared. The **substrate that is stored and learned is raw counts** — shared by every
kernel. A kernel only *parameterizes and interprets* those counts. This is what lets one core run
a cheap Naive Bayes today and a heavier noisy-OR / QMR-DT model later **with no data migration**.

The discipline that makes it real: **`BeliefState` is opaque to the core.** The engine
orchestrates and calls back into the kernel; it never inspects belief. See `architecture.md` §
Invariants.

## Scope of the core (Phase 1)

**In:** the data model (objects, attributes, cells, priors, provenance, three cell states),
sparse storage with prior-on-read, the `InferenceKernel` seam, a lightweight **default
`NaiveBayesKernel`**, the kernel-agnostic engine (session, gating, ask→answer→update→stop loop),
additive-count learning with a lock-policy hook, ambiguity detection, and debug/introspection
hooks.

**Out (downstream, not the core's job):** heavy kernels (noisy-OR / QMR-DT), any specific domain
schema, the LLM natural-language layer, domain safety rules (e.g. medical red-flags), data
ingestion pipelines, and front ends. The core must remain reusable by *any* domain, so none of
these may leak into it.

## How things fit together

```
apps  (kyh_triage, know-your-food, …)   →   kernels  (naive_bayes [default], noisy_or [phase 2])   →   kym (core)
```

Dependencies point one way only: apps depend on kernels and the core; kernels depend on the core;
the core depends on nothing above it. That one-way rule is what keeps `kym` genuinely reusable.

## Non-goals

- Not a diagnosis tool, not a domain product, not an LLM wrapper — those are apps built *on* it.
- Not a rules engine or decision tree — belief is probabilistic and recoverable by design.
- Not committed to one inference model — the kernel seam is deliberate.
