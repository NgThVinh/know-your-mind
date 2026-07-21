# kym — Know Your Mind

`kym` is a reusable, domain-agnostic probabilistic engine for guessing and recommendation. Given a
set of **objects** (dishes, jobs, diseases, animals…) described by probabilistic **attributes**,
it asks the most informative question at each step, maintains a soft belief over candidates, and
learns from outcomes — without rigid rules and without breaking when an answer is wrong.

Three pillars:

1. **Knowledge base as a probabilistic map.** Every `(object, attribute)` cell holds a Dirichlet
   count vector, not a single percentage — the mean is the probability, the total is the
   confidence.
2. **Smart questions + soft guessing.** The engine picks the next question by expected
   information gain and updates belief with soft evidence — a wrong answer only reweights
   candidates, it never eliminates them.
3. **Continuous, provenance-tracked learning.** Learning is additive: every write is tagged with
   a source and weight, auditable and retractable.

The inference math lives behind a swappable `InferenceKernel` seam; a lightweight `NaiveBayesKernel`
ships in-core as the default. See `docs/overview.md` for the full pitch, `docs/architecture.md` for
how it's built, and `docs/roadmap.md` for what ships when. `CLAUDE.md` is the operational contract
for working in this repo.

**Status:** Phase 1 (core) is stable — all 8 milestones complete, 151 tests passing, `ruff`/`ty`
clean. Phase 2 (domain apps, heavier kernels) has not started.

## Quickstart

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone <this-repo>
cd know-your-mind
uv sync
```

### Play the demo

An interactive guessing game over a small "guess the animal" dataset — six animals, six
yes/no attributes. Answer questions and watch belief update live:

```bash
uv run python scripts/play.py
```

You'll see a top-candidates table with bar charts, a question, and a numbered prompt:

```
 TOP CANDIDATES
 #  obj      score  belief
 1  cat      0.17   ████████████████████████████████
 ...

 question #1

 Q: has fur?
   [1] yes  [2] no   [q] quit
 > 
```

Pick a number to answer, or `q` to quit. The table redraws after each answer until the engine is
confident or runs out of questions.

### Run the smoke test (non-interactive)

Drives all six animals through a full session with a scripted oracle and checks that every one
converges — useful as a quick "does the whole stack still work" check:

```bash
uv run python scripts/toy_seed.py
```

### Build your own knowledge base

```python
from kym.config import EngineConfig, NaiveBayesConfig
from kym.engine.gating import PreconditionGating
from kym.engine.inference import InferenceEngine
from kym.kernel.likelihood import SoftLikelihood
from kym.kernel.naive_bayes import NaiveBayesKernel
from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.enums import SessionMode
from kym.model.object import Object
from kym.storage.memory import InMemoryStore

# 1. Define objects and attributes.
store = InMemoryStore(
    objects=[Object(id="cat"), Object(id="dog")],
    attributes=[Attribute(id="barks", value_space=["yes", "no"])],
)

# 2. Seed a Dirichlet count cell per (object, attribute): counts, not probabilities.
store.put_cell("cat", "barks", Cell({"yes": 1.0, "no": 9.0}, value_space=["yes", "no"]))
store.put_cell("dog", "barks", Cell({"yes": 9.0, "no": 1.0}, value_space=["yes", "no"]))

# 3. Wire up the default kernel and engine.
kernel = NaiveBayesKernel(store=store, likelihood=SoftLikelihood(), config=NaiveBayesConfig())
engine = InferenceEngine(
    store=store, kernel=kernel, gating=PreconditionGating(), config=EngineConfig()
)

# 4. Drive a session.
session = engine.start_session(SessionMode.GUESS)
question = engine.select_question(session)          # -> Attribute(id="barks", ...)
session = engine.apply_answer(session, question.id, "yes")
result = engine.result(session)
print(result.ranked[0].object_id)                    # -> "dog"
```

See `scripts/_toy.py` for a fuller worked example (6 objects × 6 attributes) and
`tests/behavior/` for the end-to-end scenarios (convergence, fault tolerance, learning, gating,
ambiguity, kernel seam parity) that this quickstart's guarantees rest on.

## Development

```bash
uv run pytest            # tests
uv run ruff check kym tests   # lint
uv run ty check kym      # type check
uv run ruff format .     # format
```

All four must be clean before a change is considered done — see `CLAUDE.md` for the full
operational contract (invariants, extension points, and what belongs in the core vs. an app).
