"""Hand-curated domain content for the triage walking skeleton.

Conditions (objects), symptoms (attributes, incl. one gated), human prompts,
display names, and a truth table from which Dirichlet seed counts are derived.
All domain vocabulary lives here so the kym core stays domain-agnostic. Mirrors
scripts/_toy.py's build_toy_store() pattern. The truth table was validated
against the real engine: every condition converges to itself (see plan).
"""

from kym.model.attribute import Attribute
from kym.model.cell import Cell
from kym.model.object import Object
from kym.model.predicate import Predicate
from kym.storage.memory import InMemoryStore

CONDITIONS: dict[str, str] = {
    "common_cold": "Common cold",
    "influenza": "Influenza (flu)",
    "covid19": "COVID-19",
    "allergic_rhinitis": "Allergic rhinitis",
    "migraine": "Migraine",
    "tension_headache": "Tension headache",
    "gastroenteritis": "Gastroenteritis",
}

SYMPTOMS: list[str] = [
    "fever",
    "cough",
    "sore_throat",
    "runny_nose",
    "sneezing",
    "headache",
    "body_aches",
    "fatigue",
    "nausea",
    "diarrhea",
    "loss_of_smell",
    "itchy_eyes",
    "photophobia",
    "abdominal_pain",
]

GATED_ATTR = "cough_productive"
GATE_CLAUSE: tuple[str, set[str]] = ("cough", {"yes"})

SYMPTOM_PROMPTS: dict[str, str] = {
    "fever": "Do you have a fever?",
    "cough": "Do you have a cough?",
    "sore_throat": "Do you have a sore throat?",
    "runny_nose": "Do you have a runny or blocked nose?",
    "sneezing": "Are you sneezing a lot?",
    "headache": "Do you have a headache?",
    "body_aches": "Do you have body or muscle aches?",
    "fatigue": "Are you unusually tired or fatigued?",
    "nausea": "Do you feel nauseous?",
    "diarrhea": "Do you have diarrhea?",
    "loss_of_smell": "Have you lost your sense of smell or taste?",
    "itchy_eyes": "Are your eyes itchy or watery?",
    "photophobia": "Does bright light bother your eyes?",
    "abdominal_pain": "Do you have abdominal (stomach) pain?",
    "cough_productive": "Is your cough productive (bringing up phlegm)?",
}

VALUE_SPACE: list[str] = ["yes", "no"]

# Y strong-yes, N strong-no, W weak/uncertain. Column order == SYMPTOMS + [GATED_ATTR].
#                     fev cou sor run sne hea bod fat nau dia los itc pho abd  cough_prod
_TRUTH_ROWS: dict[str, str] = {
    "common_cold": "N   Y   Y   Y   Y   N   N   W   N   N   N   N   N   N    N",
    "influenza": "Y   Y   Y   W   N   Y   Y   Y   W   N   N   N   N   N    W",
    "covid19": "Y   Y   N   W   N   W   Y   Y   N   W   Y   N   N   N    N",
    "allergic_rhinitis": "N   N   N   Y   Y   N   N   N   N   N   W   Y   N   N    N",
    "migraine": "N   N   N   N   N   Y   N   W   Y   N   N   N   Y   N    N",
    "tension_headache": "N   N   N   N   N   Y   W   W   N   N   N   N   N   N    N",
    "gastroenteritis": "W   N   N   N   N   N   W   W   Y   Y   N   N   N   Y    N",
}

_ALL_ATTRS: list[str] = [*SYMPTOMS, GATED_ATTR]
_COUNTS: dict[str, dict[str, float]] = {
    "Y": {"yes": 45.0, "no": 5.0},
    "N": {"yes": 5.0, "no": 45.0},
    "W": {"yes": 25.0, "no": 25.0},
}

TRUTH: dict[str, dict[str, str]] = {
    cond: dict(zip(_ALL_ATTRS, row.split(), strict=True)) for cond, row in _TRUTH_ROWS.items()
}


def build_triage_store() -> InMemoryStore:
    """Seed and return an in-memory store: conditions x symptoms with hand-curated counts."""
    objects = [Object(id=c, labels={"display": name}) for c, name in CONDITIONS.items()]
    attributes: list[Attribute] = [Attribute(id=s, value_space=list(VALUE_SPACE)) for s in SYMPTOMS]
    attributes.append(
        Attribute(
            id=GATED_ATTR,
            value_space=list(VALUE_SPACE),
            precondition=Predicate(clauses=[GATE_CLAUSE]),
        )
    )
    store = InMemoryStore(objects=objects, attributes=attributes)
    for cond in CONDITIONS:
        for attr in _ALL_ATTRS:
            counts = dict(_COUNTS[TRUTH[cond][attr]])
            store.put_cell(cond, attr, Cell(counts, value_space=list(VALUE_SPACE)))
    return store


def display_names() -> dict[str, str]:
    """condition_id -> human-readable name, for framing the differential."""
    return dict(CONDITIONS)
