import itertools

from kyh_triage import schema


def test_store_materializes_every_condition_symptom_cell() -> None:
    store = schema.build_triage_store()
    all_attrs = [*schema.SYMPTOMS, schema.GATED_ATTR]
    for cond in schema.CONDITIONS:
        for attr in all_attrs:
            cell = store.get_cell(cond, attr)
            assert sum(cell.counts.values()) == 50.0  # every cell is seeded (45+5 / 5+45 / 25+25)


def test_every_condition_pair_differs_on_at_least_two_strong_symptoms() -> None:
    all_attrs = [*schema.SYMPTOMS, schema.GATED_ATTR]
    for a, b in itertools.combinations(schema.CONDITIONS, 2):
        strong_opposite = sum(
            1 for s in all_attrs if {schema.TRUTH[a][s], schema.TRUTH[b][s]} == {"Y", "N"}
        )
        assert strong_opposite >= 2, f"{a} vs {b}: only {strong_opposite} discriminators"


def test_gated_attribute_has_a_precondition_on_cough() -> None:
    store = schema.build_triage_store()
    gated = store.get_attribute(schema.GATED_ATTR)
    assert gated.precondition is not None
    assert gated.precondition.clauses == [("cough", {"yes"})]
