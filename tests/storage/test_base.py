import pytest

from kym.storage.base import KnowledgeStore


def test_knowledge_store_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        KnowledgeStore()  # type: ignore[abstract]
