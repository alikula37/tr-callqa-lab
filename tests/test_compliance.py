from pathlib import Path

from tr_callqa.rag.compliance import RuleBasedComplianceChecker
from tr_callqa.rag.retriever import load_retriever

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ROOT / "data" / "policies" / "telecom_policies.yaml"


def _checker() -> RuleBasedComplianceChecker:
    return RuleBasedComplianceChecker(load_retriever(POLICIES))


def test_identity_verification_missing_is_high() -> None:
    report = _checker().check("Faturanızda 250 TL fark var, hemen iade ediyorum.")
    flags = {flag.code: flag for flag in report.flags}
    assert "identity_verification_missing" in flags
    assert flags["identity_verification_missing"].severity == "high"
    assert report.review_required is True


def test_verification_present_removes_identity_flag() -> None:
    report = _checker().check(
        "Kimliğinizi doğrulamak için son dört haneyi alabilir miyim? Faturanızda 250 TL fark var."
    )
    assert "identity_verification_missing" not in {flag.code for flag in report.flags}


def test_verification_in_context_is_recognized() -> None:
    report = _checker().check(
        "Faturanızda 250 TL fark var.",
        context="agent: Kimliğinizi doğrulamak için son dört haneyi alabilir miyim?",
    )
    assert "identity_verification_missing" not in {flag.code for flag in report.flags}


def test_commitment_without_cancellation_terms() -> None:
    report = _checker().check("12 ay taahhütlü pakete geçebiliriz.")
    assert "commitment_terms_missing" in {flag.code for flag in report.flags}


def test_prohibited_claim_is_contradicted() -> None:
    report = _checker().check("Merak etmeyin, her koşulda ceza yok.")
    flags = {flag.code: flag for flag in report.flags}
    assert flags["prohibited_claim"].severity == "high"
    assert any(claim.decision == "contradicted" for claim in report.claims)


def test_refund_without_timeline_is_low() -> None:
    report = _checker().check("Fazla çekimi iade edeceğim.")
    flags = {flag.code: flag for flag in report.flags}
    assert flags["refund_timeline_missing"].severity == "low"


def test_report_serializes() -> None:
    report = _checker().check("Faturanızda fark var.")
    payload = report.to_dict()
    assert "flags" in payload
    assert "retrieved" in payload
    assert isinstance(payload["review_required"], bool)
