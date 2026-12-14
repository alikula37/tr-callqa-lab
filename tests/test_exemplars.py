from pathlib import Path

from tr_callqa.steering.exemplars import (
    ExemplarRetriever,
    as_prompt_examples,
    load_exemplars,
)

ROOT = Path(__file__).resolve().parents[1]
EXEMPLARS = ROOT / "data" / "exemplars" / "empathy_examples.yaml"


def test_load_exemplars() -> None:
    exemplars = load_exemplars(EXEMPLARS)
    assert len(exemplars) >= 6
    assert "billing_empathy" in {exemplar.id for exemplar in exemplars}


def test_retrieve_billing_exemplar() -> None:
    retriever = ExemplarRetriever(load_exemplars(EXEMPLARS))
    hits = retriever.search("faturam yüksek geldi", top_k=2)
    assert hits
    assert hits[0].id == "billing_empathy"


def test_empty_exemplar_query() -> None:
    retriever = ExemplarRetriever(load_exemplars(EXEMPLARS))
    assert retriever.search("") == []


def test_prompt_examples_shape() -> None:
    examples = as_prompt_examples(load_exemplars(EXEMPLARS)[:1])
    assert set(examples[0]) == {"customer", "response"}
