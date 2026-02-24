from pathlib import Path

from processmap_agent.application.pipeline import analyze_refined


def test_sla_opportunity_attaches_to_support_step() -> None:
    fixture_dir = Path(__file__).parent / "fixtures"
    base = (fixture_dir / "base_process.txt").read_text(encoding="utf-8")
    answers = (fixture_dir / "answers.txt").read_text(encoding="utf-8")
    res = analyze_refined(base_text=base, answers_text=answers)

    by_id = {n.id: n for n in res.process_spec.nodes}
    sla_opp = next(
        (
            o
            for o in res.automation_opportunities
            if o.id == "OPP_SLA_MONITOR" or o.category == "sla"
        ),
        None,
    )
    assert sla_opp is not None
    assert sla_opp.related_step_ids
    assert any(
        sid in by_id
        and (
            "поддерж" in by_id[sid].label.lower()
            or "тикет" in by_id[sid].label.lower()
            or "sla" in by_id[sid].label.lower()
        )
        for sid in sla_opp.related_step_ids
    )
