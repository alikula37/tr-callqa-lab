"""Streamlit dashboard for local demos.

Run:
    uv run streamlit run src/tr_callqa/dashboard/app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from tr_callqa.empathy.rubric import load_rubric
from tr_callqa.qa.scorecard import load_qa_rubric
from tr_callqa.rag.compliance import check_compliance, default_retriever

ROOT = Path(__file__).resolve().parents[3]
EMPATHY_RUBRIC = ROOT / "rubrics" / "empathy_v1.json"
QA_RUBRIC = ROOT / "rubrics" / "qa_v1.json"


def main() -> None:
    st.set_page_config(page_title="tr-callqa-lab", layout="wide")
    st.title("tr-callqa-lab")
    st.caption("Turkish call center QA and empathy evaluation — synthetic/public data only.")

    empathy = load_rubric(EMPATHY_RUBRIC)
    qa = load_qa_rubric(QA_RUBRIC)
    retriever = default_retriever()

    compliance_tab, qa_tab, empathy_tab = st.tabs(
        ["Compliance", "QA scorecard", "Empathy aggregate"]
    )

    with compliance_tab:
        context = st.text_area("Önceki bağlam (opsiyonel)", height=100)
        agent_text = st.text_area(
            "Ajan yanıtı",
            height=160,
            value=(
                "Faturanızda 250 TL fark var. "
                "Kimliğinizi doğrulamak için son dört haneyi alabilir miyim? "
                "İadeyi 3-5 iş günü içinde yapacağım."
            ),
        )
        if st.button("Compliance kontrol et"):
            report = check_compliance(agent_text, retriever, context=context)
            st.metric("İnceleme gerekli", "evet" if report.review_required else "hayır")
            st.json(report.to_dict())

    with qa_tab:
        st.write(
            f"Rubrik: `{qa.version}` — kritik eşikler: identity/compliance ≥ 3, resolution ≥ 2"
        )
        scores = {}
        for criterion in qa.criteria:
            scores[criterion.id] = st.slider(
                f"{criterion.name_tr} ({criterion.id})",
                0.0,
                4.0,
                2.0,
                0.5,
            )
        evaluation = qa.evaluate(scores)
        st.metric("Genel skor", evaluation["overall"])
        st.metric("Kapsam", evaluation["coverage"])
        st.write("Etiket:", evaluation["display_label"])
        st.json(evaluation)

    with empathy_tab:
        scores = {}
        for dimension in empathy.dimensions:
            scores[dimension.id] = st.slider(
                f"{dimension.name_tr} ({dimension.id})",
                0.0,
                4.0,
                2.5,
                0.5,
            )
        overall = empathy.weighted_score(scores)
        st.metric("Empati skoru", overall)
        st.write("Etiket:", empathy.score_label(overall))


if __name__ == "__main__":
    main()
