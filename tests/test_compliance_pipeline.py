from tr_callqa.data.synthetic import GenerateConfig, generate_calls
from tr_callqa.empathy.annotation import build_response_tasks
from tr_callqa.rag.compliance import check_compliance, default_retriever

SEED = 14
N_CALLS = 200


def _agent_text(call: dict) -> str:
    return " ".join(turn["text"] for turn in call["turns"] if turn.get("role") == "agent")


def _customer_text(call: dict) -> str:
    return " ".join(turn["text"] for turn in call["turns"] if turn.get("role") == "customer")


def _codes(report) -> set[str]:
    return {flag.code for flag in report.flags}


def test_compliance_pipeline_properties(tmp_path) -> None:
    calls = generate_calls(
        GenerateConfig(n_calls=N_CALLS, seed=SEED, audio_mode="none"),
        tmp_path / "calls",
    )
    retriever = default_retriever()

    clean = [call for call in calls if not call.defects]
    missing_verification = [call for call in calls if "missing_verification" in call.defects]
    wrong_policy = [call for call in calls if "wrong_policy" in call.defects]
    assert clean
    assert len(missing_verification) >= 10
    assert len(wrong_policy) >= 10

    clean_reports = [
        check_compliance(
            _agent_text(call.to_dict()),
            retriever,
            context=_customer_text(call.to_dict()),
        )
        for call in clean
    ]
    assert sum(report.review_required for report in clean_reports) == 0

    verification_reports = [
        check_compliance(
            _agent_text(call.to_dict()),
            retriever,
            context=_customer_text(call.to_dict()),
        )
        for call in missing_verification
    ]
    verification_recall = sum(
        "identity_verification_missing" in _codes(report) for report in verification_reports
    ) / len(verification_reports)
    assert verification_recall >= 0.9

    policy_reports = [
        check_compliance(
            _agent_text(call.to_dict()),
            retriever,
            context=_customer_text(call.to_dict()),
        )
        for call in wrong_policy
    ]
    policy_recall = sum("prohibited_claim" in _codes(report) for report in policy_reports) / len(
        policy_reports
    )
    assert policy_recall >= 0.9

    clean_tasks = [task for call in clean for task in build_response_tasks(call)]
    task_reports = [
        check_compliance(task.agent_text, retriever, context=task.context) for task in clean_tasks
    ]
    assert sum(report.review_required for report in task_reports) == 0
