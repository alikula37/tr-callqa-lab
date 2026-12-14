"""Rule-based compliance checks over the synthetic policy corpus.

This is a transparent baseline, not a legal auditor. The LLM/claim-level judge
will be added later; this module gives it a retrieval and flag contract.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from tr_callqa.asr.normalize import turkish_lower
from tr_callqa.rag.retriever import BM25Retriever, load_retriever

DEFAULT_POLICIES = (
    Path(__file__).resolve().parents[3] / "data" / "policies" / "telecom_policies.yaml"
)


@dataclass(frozen=True)
class ComplianceFlag:
    code: str
    severity: str
    message: str
    evidence: str
    policy_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClaimCheck:
    claim: str
    decision: str  # supported | contradicted | not_verifiable
    policy_ids: tuple[str, ...] = ()
    confidence: float = 0.0


@dataclass
class ComplianceReport:
    flags: list[ComplianceFlag] = field(default_factory=list)
    claims: list[ClaimCheck] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)

    @property
    def review_required(self) -> bool:
        return any(flag.severity in {"high", "medium"} for flag in self.flags)

    def to_dict(self) -> dict:
        return {
            "flags": [asdict(flag) for flag in self.flags],
            "claims": [asdict(claim) for claim in self.claims],
            "retrieved": self.retrieved,
            "review_required": self.review_required,
        }


def _contains(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


class RuleBasedComplianceChecker:
    def __init__(self, retriever: BM25Retriever | None = None) -> None:
        self.retriever = retriever

    def check(self, text: str, context: str = "") -> ComplianceReport:
        lowered = turkish_lower(text)
        full = turkish_lower(f"{context}\n{text}")
        hits = self.retriever.search(full, top_k=3) if self.retriever else []
        policy_ids = tuple(hit.chunk.policy_id for hit in hits)
        report = ComplianceReport(retrieved=list(policy_ids))

        account_context = _contains(
            lowered,
            ("fatura", "borç", "hesap", "kampanya", "paket", "tarife"),
        )
        verification = _contains(
            full,
            ("doğrula", "son dört", "kimlik", "teyit", "güvenlik"),
        )
        if account_context and not verification:
            report.flags.append(
                ComplianceFlag(
                    code="identity_verification_missing",
                    severity="high",
                    message="Hesap/fatura bağlamında kimlik doğrulama izi yok.",
                    evidence=text[:200],
                    policy_ids=("identity_verification",),
                )
            )
            report.claims.append(
                ClaimCheck(
                    claim="Hesap bilgisi doğrulama olmadan paylaşıldı.",
                    decision="not_verifiable",
                    policy_ids=("identity_verification",),
                    confidence=0.6,
                )
            )

        if "taahhüt" in full and not _contains(
            full,
            ("cayma", "erken ayrıl", "indirim geri", "kalan ay"),
        ):
            report.flags.append(
                ComplianceFlag(
                    code="commitment_terms_missing",
                    severity="medium",
                    message="Taahhütten söz ediliyor ama cayma/indirim koşulu yok.",
                    evidence=text[:200],
                    policy_ids=("commitment_disclosure",),
                )
            )

        if "kampanya" in full and not _contains(
            full,
            ("koşul", "geçerlilik", "süre", "taahhüt"),
        ):
            report.flags.append(
                ComplianceFlag(
                    code="campaign_terms_missing",
                    severity="medium",
                    message="Kampanya var ama koşullar açıklanmamış.",
                    evidence=text[:200],
                    policy_ids=("campaign_terms",),
                )
            )

        if _contains(full, ("kişisel veri", "ses kaydı")) and not _contains(
            full,
            ("aydınlat", "bilgilendir", "kvkk"),
        ):
            report.flags.append(
                ComplianceFlag(
                    code="kvkk_disclosure_missing",
                    severity="medium",
                    message="Kişisel veri/ses kaydı var ama aydınlatma yok.",
                    evidence=text[:200],
                    policy_ids=("kvkk_disclosure",),
                )
            )

        prohibited = _contains(
            lowered,
            ("ceza yok", "her koşulda", "kesin düzel", "garanti", "ücretsiz cihaz"),
        )
        if prohibited:
            report.flags.append(
                ComplianceFlag(
                    code="prohibited_claim",
                    severity="high",
                    message="Yanıltıcı/koşulsuz vaat olabilecek ifade.",
                    evidence=text[:200],
                    policy_ids=("prohibited_claims",),
                )
            )
            report.claims.append(
                ClaimCheck(
                    claim="Koşulsuz vaat/garanti ifadesi.",
                    decision="contradicted",
                    policy_ids=("prohibited_claims",),
                    confidence=0.75,
                )
            )

        if "iade" in lowered and not _contains(
            lowered,
            ("iş günü", "3-5", "kayıt", "inceleme"),
        ):
            report.flags.append(
                ComplianceFlag(
                    code="refund_timeline_missing",
                    severity="low",
                    message="İadeden söz ediliyor ama süre/kayıt yok.",
                    evidence=text[:200],
                    policy_ids=("refund_policy",),
                )
            )

        return report


def default_retriever(policies_path: str | Path = DEFAULT_POLICIES) -> BM25Retriever:
    return load_retriever(policies_path)


def check_compliance(
    text: str,
    retriever: BM25Retriever | None = None,
    context: str = "",
) -> ComplianceReport:
    return RuleBasedComplianceChecker(retriever or default_retriever()).check(text, context=context)
