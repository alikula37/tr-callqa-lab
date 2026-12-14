from pathlib import Path

from tr_callqa.rag.retriever import load_policies, load_retriever

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ROOT / "data" / "policies" / "telecom_policies.yaml"


def test_load_policies() -> None:
    chunks = load_policies(POLICIES)
    assert len(chunks) >= 8
    assert "identity_verification" in {chunk.policy_id for chunk in chunks}


def test_identity_query_ranks_identity_policy() -> None:
    retriever = load_retriever(POLICIES)
    hits = retriever.search("kimlik doğrulama son dört hane", top_k=3)
    assert hits
    assert hits[0].chunk.policy_id == "identity_verification"


def test_commitment_query_ranks_commitment_policy() -> None:
    retriever = load_retriever(POLICIES)
    hits = retriever.search("taahhüt cayma bedeli erken ayrılma", top_k=3)
    assert hits
    assert hits[0].chunk.policy_id == "commitment_disclosure"


def test_empty_query_returns_nothing() -> None:
    retriever = load_retriever(POLICIES)
    assert retriever.search("") == []


def test_turkish_case_is_normalized() -> None:
    retriever = load_retriever(POLICIES)
    hits = retriever.search("KİMLİK DOĞRULAMA")
    assert hits
    assert hits[0].chunk.policy_id == "identity_verification"
