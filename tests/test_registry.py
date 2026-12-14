from tr_callqa.eval.registry import (
    add_sample,
    connect,
    create_run,
    fetch_run,
    init_db,
    log_human_rating,
    log_judge_score,
    log_metric,
)


def test_registry_roundtrip(tmp_path) -> None:
    connection = connect(tmp_path / "registry.sqlite")
    init_db(connection)

    create_run(
        connection,
        run_id="run-1",
        dataset_hash="abc",
        model_id="judge-1",
        prompt_hash="def",
        config={"temperature": 0.0},
    )
    add_sample(
        connection,
        sample_id="s1",
        run_id="run-1",
        task_id="t1",
        call_id="c1",
        condition_name="baseline",
        output={"text": "hello"},
    )
    log_judge_score(
        connection,
        run_id="run-1",
        sample_id="s1",
        dimension="validation",
        score=3.0,
        judge_model="judge-1",
        confidence=0.8,
        evidence="quote",
    )
    log_human_rating(
        connection,
        sample_id="s1",
        rater_id="r1",
        dimension="validation",
        score=2.5,
    )
    log_metric(connection, run_id="run-1", metric="qwk", value=0.7, ci_low=0.6, ci_high=0.8)

    run = fetch_run(connection, "run-1")
    assert run is not None
    assert run["run"]["run_id"] == "run-1"
    assert run["n_samples"] == 1
    assert run["metrics"][0]["metric"] == "qwk"
    connection.close()


def test_missing_run_returns_none(tmp_path) -> None:
    connection = connect(tmp_path / "registry.sqlite")
    init_db(connection)
    assert fetch_run(connection, "missing") is None
    connection.close()
