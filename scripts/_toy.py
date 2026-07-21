"""Toy dataset + oracle for the demo scripts (NOT part of the core; lives in
scripts/ so the domain-agnostic core stays free of any vocabulary).

Shared by toy_seed.py and play.py. Importable because running
`python scripts/<name>.py` puts this directory on sys.path[0].
"""

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.storage.memory import InMemoryStore

ANIMALS = ["cat", "dog", "salmon", "eagle", "snake", "bee"]

# has_fur/lays_eggs/can_fly/lives_in_water/barks/has_feathers alone leave four
# animal pairs identical on all but one attribute (cat/dog, salmon/snake,
# eagle/bee, snake/bee). A single distinguishing yes/no question can never
# push a NaiveBayesKernel posterior above ~0.85 (SoftLikelihood's fixed
# match/mismatch ratio), so those pairs could never cross the default 0.9
# confidence_threshold -- every session exhausted instead of concluding.
# meows/is_insect/is_reptile are each true for exactly one animal, which can
# only ever ADD to pairwise distinguishability (never create a new near-twin
# pair): every animal now differs from every other on >=2 attributes.
ATTRIBUTES = [
    "has_fur",
    "lays_eggs",
    "can_fly",
    "lives_in_water",
    "barks",
    "has_feathers",
    "meows",
    "is_insect",
    "is_reptile",
]

# Truth table: TRUTH[animal][attribute] = "yes" | "no". Every row is unique,
# and every pair of rows differs on at least two attributes.
TRUTH: dict[str, dict[str, str]] = {
    "cat": {
        "has_fur": "yes",
        "lays_eggs": "no",
        "can_fly": "no",
        "lives_in_water": "no",
        "barks": "no",
        "has_feathers": "no",
        "meows": "yes",
        "is_insect": "no",
        "is_reptile": "no",
    },
    "dog": {
        "has_fur": "yes",
        "lays_eggs": "no",
        "can_fly": "no",
        "lives_in_water": "no",
        "barks": "yes",
        "has_feathers": "no",
        "meows": "no",
        "is_insect": "no",
        "is_reptile": "no",
    },
    "salmon": {
        "has_fur": "no",
        "lays_eggs": "yes",
        "can_fly": "no",
        "lives_in_water": "yes",
        "barks": "no",
        "has_feathers": "no",
        "meows": "no",
        "is_insect": "no",
        "is_reptile": "no",
    },
    "eagle": {
        "has_fur": "no",
        "lays_eggs": "yes",
        "can_fly": "yes",
        "lives_in_water": "no",
        "barks": "no",
        "has_feathers": "yes",
        "meows": "no",
        "is_insect": "no",
        "is_reptile": "no",
    },
    "snake": {
        "has_fur": "no",
        "lays_eggs": "yes",
        "can_fly": "no",
        "lives_in_water": "no",
        "barks": "no",
        "has_feathers": "no",
        "meows": "no",
        "is_insect": "no",
        "is_reptile": "yes",
    },
    "bee": {
        "has_fur": "no",
        "lays_eggs": "yes",
        "can_fly": "yes",
        "lives_in_water": "no",
        "barks": "no",
        "has_feathers": "no",
        "meows": "no",
        "is_insect": "yes",
        "is_reptile": "no",
    },
}

_VALUE_SPACE = ["yes", "no"]
# Sharpened from the original 9:1 (mean 0.83) to 49:1 (mean 0.96): raises the
# ceiling a single matching answer can push a candidate toward, on top of the
# truth-table fix above which removes the near-twin-pair ceiling itself.
_COUNT_TRUE = 49.0
_COUNT_FALSE = 1.0


def build_toy_store() -> InMemoryStore:
    objects = [Object(id=a) for a in ANIMALS]
    attributes = [Attribute(id=attr, value_space=list(_VALUE_SPACE)) for attr in ATTRIBUTES]
    store = InMemoryStore(objects=objects, attributes=attributes)
    for animal in ANIMALS:
        for attr in ATTRIBUTES:
            true_value = TRUTH[animal][attr]
            counts = {v: (_COUNT_TRUE if v == true_value else _COUNT_FALSE) for v in _VALUE_SPACE}
            store.put_cell(animal, attr, Cell(counts, value_space=list(_VALUE_SPACE)))
    return store


def oracle(store: InMemoryStore, target_id: str, attribute_id: str) -> str:
    """The target's answer: the highest-count value in its cell (store-driven,
    so a wrongly-peaked cell would surface as a convergence failure)."""
    cell = store.get_cell(target_id, attribute_id)
    return max(_VALUE_SPACE, key=lambda v: cell.counts.get(v, 0.0))
