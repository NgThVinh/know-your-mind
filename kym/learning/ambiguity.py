from kym.storage.base import KnowledgeStore

# ponytail: tunable thresholds for "high-count bimodal". Revisit once real
# data shows what confidence/mean levels actually indicate a genuinely
# ambiguous (vs. merely early-observed) cell.
MIN_CONFIDENCE_FOR_AMBIGUITY = 4.0
AMBIGUITY_MEAN_THRESHOLD = 0.35
MIN_AMBIGUOUS_VALUES = 2


class AmbiguityDetector:
    """Flags high-count bimodal cells for an attribute (reword the question
    rather than treat the cell as merely unobserved). See architecture.md
    section 6.
    """

    def __init__(self, store: KnowledgeStore) -> None:
        self._store = store

    def detect(self, attribute_id: str) -> list[str]:
        attribute = self._store.get_attribute(attribute_id)
        flagged = []
        for object_id, cell in self._store.cells_for_attribute(attribute_id):
            if cell.confidence() < MIN_CONFIDENCE_FOR_AMBIGUITY:
                continue
            values_above_threshold = sum(
                1 for v in attribute.value_space if cell.mean(v) >= AMBIGUITY_MEAN_THRESHOLD
            )
            if values_above_threshold >= MIN_AMBIGUOUS_VALUES:
                flagged.append(object_id)
        return flagged
