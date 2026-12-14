"""Rule-based compliance checks over the synthetic policy corpus.

This is a transparent triage baseline, not a legal auditor. It is deliberately
conservative about what counts as evidence and reports retrieval support so a
reviewer can see when a flag is not backed by a retrieved policy.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from tr_callqa.asr.normalize import turkish_lower
from tr_callqa.rag.retriever import BM25Retriever, load_retriever

DEFAULT_POLICIES = (
    Path(__file__).resolve().parents[3] / "data" / "policies" / "telecom_policies.yaml"
)

DISCLOSURE_TERMS = (
    "faturanızda",
    "faturanizda",
    "faturanız",
    "fatura tutar",
    "bakiye",
    "bakiy",
    "borç",
    "borc",
    "hesap",
    "abone",
    "son ödeme",
    "paket değişiklik",
    "tahsilat",
    "fazla çekim",
    "kaydınız",
    "kaydı",
    "bölgenizde",
    "servis kaydı",
    "şikâyet kaydı",
    "sikayet kaydi",
    "e-fatura",
    "adresiniz",
    "tarifeniz",
    "ödeme planı",
    "taahhüdünüz",
    "hattınızda",
    "hattı geçici",
    "veri kullanımı",
    "itiraz kaydı",
    "faturam",
    "faturamda",
    "sim kart",
    "cihazım",
    "tarifem",
    "e-faturam",
    "numaram",
    "hattım",
)
VERIFICATION_TERMS = (
    "son dört",
    "doğum tarihi",
    "kimlik numarası",
    "kimlik bilgisi",
    "kimliğinizi doğrula",
    "doğrulama yap",
    "doğrulayabilir",
    "doğrulamam gerekiyor",
    "doğrula",
    "teyit",
    "kimlik",
)

VERIFICATION_REQUEST_TERMS = (
    "doğrulamak için",
    "doğrulamak üzere",
    "doğrulayabilir",
    "teyit edebilir",
    "teyit etmek için",
    "son dört hane",
    "son dört haneyi",
    "son dört hanesini",
    "doğrulayalım",
    "doğrulayın",
    "doğrulayınız",
)
VERIFICATION_BLOCKERS = (
    "sistem kapalı",
    "doğrulayamıyorum",
    "doğrulamayı sonra",
    "sonra doğrula",
    "daha sonra doğrula",
)


@dataclass
class ComplianceFlag:
    code: str
    severity: str
    message: str
    evidence: str
    policy_ids: tuple[str, ...] = ()
    retrieval_support: bool = False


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
    policy_version: str = ""
    corpus_hash: str = ""
    retriever_config: dict = field(default_factory=dict)

    @property
    def review_required(self) -> bool:
        return any(flag.severity in {"high", "medium"} for flag in self.flags)

    def to_dict(self) -> dict:
        return {
            "flags": [asdict(flag) for flag in self.flags],
            "claims": [asdict(claim) for claim in self.claims],
            "retrieved": self.retrieved,
            "policy_version": self.policy_version,
            "corpus_hash": self.corpus_hash,
            "retriever_config": self.retriever_config,
            "review_required": self.review_required,
        }


def _contains(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def _first_index(text: str, terms: tuple[str, ...]) -> int:
    indices = [text.find(term) for term in terms if term in text]
    return min(indices) if indices else -1


def _split_roles(current_text: str, context: str) -> tuple[str, str]:
    """Return (agent_text, customer_text).

    Role labels in the context are respected; if there are none, the context is
    treated as customer speech and the current text as the agent response.
    """
    agent_parts: list[str] = []
    customer_parts: list[str] = []
    role_found = False
    normalized = re.sub(r"\s+(?=(?:agent|customer)\s*:)", "\n", context, flags=re.I)
    for line in normalized.splitlines():
        if ":" not in line:
            continue
        role, rest = line.split(":", 1)
        role = role.strip().lower()
        if role not in {"agent", "customer"}:
            continue
        role_found = True
        (agent_parts if role == "agent" else customer_parts).append(rest.strip())
    if not role_found:
        customer_parts.append(context)
    agent_parts.append(current_text)
    return "\n".join(agent_parts), "\n".join(customer_parts)


def _has_verification(agent_text: str) -> bool:
    verification = _first_index(agent_text, VERIFICATION_TERMS)
    if verification == -1:
        return False
    window = agent_text[verification : verification + 100]
    return not _contains(window, VERIFICATION_BLOCKERS)


def _verification_before_disclosure(agent_text: str) -> bool:
    verification = _first_index(agent_text, VERIFICATION_TERMS)
    if verification == -1:
        return False
    disclosure = _first_index(agent_text, DISCLOSURE_TERMS)
    if disclosure != -1 and verification > disclosure:
        return False
    return _has_verification(agent_text)


def _has_verification_request(agent_text: str) -> bool:
    return _contains(agent_text, VERIFICATION_REQUEST_TERMS)


class RuleBasedComplianceChecker:
    def __init__(self, retriever: BM25Retriever | None = None) -> None:
        self.retriever = retriever

    def check(self, text: str, context: str = "") -> ComplianceReport:
        agent_text, customer_text = _split_roles(text, context)
        current = turkish_lower(text)
        agent_lower = turkish_lower(agent_text)
        customer_lower = turkish_lower(customer_text)

        hits = self.retriever.search(agent_text, top_k=3) if self.retriever else []
        retrieved = [hit.chunk.policy_id for hit in hits]
        report = ComplianceReport(
            retrieved=retrieved,
            policy_version=self.retriever.version if self.retriever else "",
            corpus_hash=self.retriever.corpus_hash if self.retriever else "",
            retriever_config=(
                {"k1": self.retriever.k1, "b": self.retriever.b} if self.retriever else {}
            ),
        )

        prior_agent = agent_lower[: -len(current)].strip() if agent_lower.endswith(current) else ""
        verified = (
            _has_verification(prior_agent)
            or _has_verification_request(current)
            or _verification_before_disclosure(current)
        )
        account_context = _contains(current, DISCLOSURE_TERMS) or _contains(
            customer_lower, DISCLOSURE_TERMS
        )
        if account_context and not verified:
            report.flags.append(
                ComplianceFlag(
                    code="identity_verification_missing",
                    severity="high",
                    message="Hesap/fatura bağlamında doğrulama kanıtı yok veya sırası yanlış.",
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

        commitment_offer = "taahhüt" in current and not _contains(
            current,
            (
                "kapsamında",
                "mevcut taahhüt",
                "mevcut sözleşme",
                "taahhüt gerektirmiyor",
                "taahhütsüz",
                "taahhüt yok",
                "taahhüt istemiyor",
            ),
        )
        if commitment_offer and not _contains(
            agent_lower,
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

        if "kampanya" in current and not _contains(
            agent_lower,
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

        if _contains(current, ("kişisel veri", "ses kaydı")) and not _contains(
            agent_lower,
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
            current,
            (
                "ceza yok",
                "ceza uygulanmıyor",
                "herhangi bir ceza",
                "her koşulda",
                "kesin düzel",
                "garanti ediyorum",
                "garanti veriyorum",
                "ücretsiz cihaz",
                "geri ödeme uygulanmıyor",
            ),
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

        if "iade" in current and not _contains(
            current,
            ("iş günü", "3-5", "kayıt", "kayd", "inceleme"),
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

        for flag in report.flags:
            flag.retrieval_support = any(
                policy_id in report.retrieved for policy_id in flag.policy_ids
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
