import copy
import re
from pathlib import Path

from processmap_agent.application.pipeline import (
    _overlay_answers_metadata,
    _rebalance_rules_inputs,
    _safe_augment_rules_from_answers,
    _safe_fill_rules,
    analyze,
    analyze_refined,
)
from processmap_agent.domain.models import NodeType, ProcessInput, ProcessNode, ProcessSpec


def test_analyze_returns_mermaid_and_opportunities() -> None:
    res = analyze(
        ProcessInput(
            process_text=(
                "Клиент оставляет заявку -> менеджер готовит КП -> юрист согласует договор "
                "-> бухгалтер выставляет счет -> клиент оплачивает"
            ),
            desired_formats=["mermaid"],
            roles=["Менеджер", "Юрист", "Бухгалтер"],
        )
    )
    assert res.diagrams
    assert any(getattr(d, "type", None) == "mermaid" for d in res.diagrams)
    assert len(res.automation_opportunities) >= 5
    assert len(res.automation_opportunities) <= 10
    assert all(1 <= o.impact <= 5 for o in res.automation_opportunities)
    assert all(1 <= o.effort <= 5 for o in res.automation_opportunities)
    assert all(o.priority in {"high", "medium", "low"} for o in res.automation_opportunities)
    assert res.validation_report.issues is not None
    assert len(res.clarifying_questions) >= 5
    assert len([q for q in res.clarifying_questions if q.critical]) >= 3
    assert res.process_spec_md
    assert res.automation_backlog_md
    assert "source_segments" in res.run_trace


def test_refine_answers_not_treated_as_steps() -> None:
    base = "Клиент оставляет заявку -> менеджер готовит КП -> клиент оплачивает"
    answers = (
        "Q2: Сделай основной поток без лишних веток.\n"
        "Q3: SLA 4 часа.\n"
        "Q4: Роли: Клиент, Менеджер, Бухгалтерия.\n"
        "Q5: Источник истины — CRM."
    )
    res = analyze_refined(base_text=base, answers_text=answers)
    labels = [
        n.label.lower() for n in res.process_spec.nodes if n.type.value in {"task", "gateway"}
    ]
    assert not any("сделай основной поток" in lbl for lbl in labels)
    assert not any("q2" in lbl or "q3" in lbl or "источник истины" in lbl for lbl in labels)
    assert any(
        "sla" in x.lower() or "час" in x.lower()
        for x in res.process_spec.sla + res.process_spec.rules
    )


class _FakeLLMClient:
    def extract_process_json(self, req: object) -> dict:
        return {
            "process_name": "Продажи",
            "roles": ["Клиент", "Менеджер"],
            "nodes": [
                {"key": "start", "type": "start", "label": "Start"},
                {
                    "key": "n1",
                    "type": "task",
                    "label": "Клиент оставляет заявку",
                    "role": "Клиент",
                    "source_segments": ["S001"],
                },
                {
                    "key": "g1",
                    "type": "gateway",
                    "label": "Есть данные?",
                    "role": "Менеджер",
                    "source_segments": ["S002"],
                },
                {
                    "key": "n2",
                    "type": "task",
                    "label": "Подготовить КП",
                    "role": "Менеджер",
                    "source_segments": ["S002"],
                },
                {
                    "key": "n3",
                    "type": "task",
                    "label": "Запросить документы",
                    "role": "Менеджер",
                    "source_segments": ["S002"],
                },
                {"key": "end", "type": "end", "label": "End"},
            ],
            "edges": [
                {"source": "start", "target": "n1", "condition": None, "source_segments": ["S001"]},
                {"source": "n1", "target": "g1", "condition": None, "source_segments": ["S002"]},
                {
                    "source": "g1",
                    "target": "n2",
                    "condition": "Да: данные полные",
                    "source_segments": ["S002"],
                },
                {
                    "source": "g1",
                    "target": "n3",
                    "condition": "Нет: данных не хватает",
                    "source_segments": ["S002"],
                },
                {"source": "n2", "target": "end", "condition": None, "source_segments": ["S002"]},
                {"source": "n3", "target": "end", "condition": None, "source_segments": ["S002"]},
            ],
            "exceptions": ["Нет документов"],
            "rules": ["КП отправить в течение 1 часа"],
            "sla": ["SLA ответа 4 часа"],
            "inputs": ["Заявка клиента"],
            "outputs": ["КП или запрос документов"],
            "assumptions": [],
        }


def test_refine_with_fake_llm_client_uses_answers_as_metadata() -> None:
    res = analyze_refined(
        base_text="Клиент оставляет заявку. Если данных нет, менеджер просит документы.",
        answers_text="Исходы: да/нет. SLA 4 часа. Не добавляй служебные узлы.",
        llm_client=_FakeLLMClient(),
    )
    labels = [n.label for n in res.process_spec.nodes]
    assert "Условие выполнено" not in labels
    assert "Слияние веток" not in labels
    gateways = [n for n in res.process_spec.nodes if n.type.value == "gateway"]
    assert gateways
    outgoing = [e for e in res.process_spec.edges if e.source == gateways[0].id]
    assert len(outgoing) >= 2
    assert all(e.condition for e in outgoing)


def test_refine_updates_gateways_with_meaningful_conditions() -> None:
    res = analyze_refined(
        base_text="Клиент оставляет заявку. Если данных нет то запросить документы иначе отправить КП.",
        answers_text="Q2: Для условия два исхода. Q3: Да — данные полные, Нет — данных не хватает.",
    )
    labels = [n.label for n in res.process_spec.nodes]
    assert "Условие выполнено" not in labels
    assert "Иначе" not in labels
    assert "Слияние веток" not in labels
    gateways = [n for n in res.process_spec.nodes if n.type.value == "gateway"]
    assert gateways
    outgoing = [e for e in res.process_spec.edges if e.source == gateways[0].id]
    assert len(outgoing) >= 2
    assert any((e.condition or "").startswith("Да:") for e in outgoing)
    assert any((e.condition or "").startswith("Нет:") for e in outgoing)


def test_refine_run_trace_uses_base_input_and_answers_excerpt() -> None:
    base = (
        "Клиент оставляет заявку -> Оператор проверяет -> Менеджер готовит КП -> "
        "Юрист согласует договор -> Бухгалтер выставляет счет -> Клиент подписывает акт"
    )
    answers = (
        "Роли и кто что делает: Клиент, Оператор, Менеджер, Юрист, Бухгалтерия.\n"
        "SLA: ответ клиенту 4 часа.\n"
        "Источник истины: CRM."
    )
    res = analyze_refined(base_text=base, answers_text=answers)
    trace = res.run_trace
    assert trace["mode"] == "refine"
    assert str(trace["input_excerpt"]).startswith("Клиент оставляет заявку")
    assert str(trace["answers_excerpt"]).startswith("Роли и кто что делает")
    assert isinstance(trace.get("timings_ms"), dict)
    assert "base_hash" in trace and "answers_hash" in trace
    labels = [n.label for n in res.process_spec.nodes if n.type.value in {"task", "gateway"}]
    assert not any(lbl.startswith("Роли") or lbl.startswith("SLA") for lbl in labels)


def test_questions_shrink_after_refine() -> None:
    base = (
        "Клиент оставляет заявку. Если бюджет подтвержден то менеджер готовит КП иначе закрыть сделку. "
        "Далее согласовать договор, выставить счет и получить оплату."
    )
    initial = analyze(ProcessInput(process_text=base, desired_formats=["mermaid"]))
    refined = analyze_refined(
        base_text=base,
        answers_text=(
            "Q2: Роли — Клиент, Менеджер, Юрист, Бухгалтерия.\n"
            "Q3: SLA ответа 4 часа, эскалация через 8 часов.\n"
            "Q4: Правила: КП и договор обязательны, счет выставляется после согласования.\n"
            "Q5: Исключения: нет документов, нет оплаты. Входные данные: заявка, реквизиты. "
            "Источник истины — CRM."
        ),
    )
    assert len(refined.clarifying_questions) <= 6
    assert len(refined.clarifying_questions) < len(initial.clarifying_questions)


def test_overlay_priority_not_in_sla() -> None:
    res = analyze_refined(
        base_text="Клиент оставляет заявку -> менеджер обрабатывает заявку",
        answers_text="Приоритеты: P2 — 2 раб. часа; P3 — 4 часа\nSLA: первый ответ 2 раб. часа",
    )
    joined_sla = " | ".join(res.process_spec.sla).lower()
    joined_priority = " | ".join(res.process_spec.priority_rules).lower()
    assert "p2" in joined_priority or "p3" in joined_priority
    assert "p2" not in joined_sla and "p3" not in joined_sla


def test_priority_rules_not_in_sla() -> None:
    test_overlay_priority_not_in_sla()


def test_priority_not_in_sla() -> None:
    test_overlay_priority_not_in_sla()


def test_overlay_does_not_split_hours_by_dot() -> None:
    res = analyze_refined(
        base_text="Менеджер принимает заявку",
        answers_text="SLA: первый ответ за 2 раб. часа",
    )
    assert any("2 раб. часа" in x for x in res.process_spec.sla)


def test_no_dot_split_hours() -> None:
    test_overlay_does_not_split_hours_by_dot()


def test_sla_extracted_from_task_label() -> None:
    res = analyze(
        ProcessInput(
            process_text="Администратор отвечает клиенту; SLA: первый ответ 15 минут -> Менеджер продолжает",
            desired_formats=["mermaid"],
        )
    )
    labels = [n.label for n in res.process_spec.nodes if n.type.value == "task"]
    assert not any("SLA:" in lbl for lbl in labels)
    assert any("15 минут" in x for x in res.process_spec.sla)


def test_sla_filter_requires_time_unit() -> None:
    res = analyze_refined(
        base_text="Старт внедрения -> Акт -> Закрытие сделки",
        answers_text="SLA: Акт -> закрытие сделки\nSLA: первый ответ до 2 часов",
    )
    assert any("2 час" in x.lower() for x in res.process_spec.sla)
    assert not any("акт -> закрытие" in x.lower() for x in res.process_spec.sla)
    assert any("акт -> закрытие" in x.lower() for x in res.process_spec.rules)
    assert int(res.run_trace.get("counts_sla_filtered_out", 0)) >= 1


def test_sla_metric_filter() -> None:
    test_sla_filter_requires_time_unit()


def test_support_removed_from_main_path_to_exceptions() -> None:
    res = analyze(
        ProcessInput(
            process_text=(
                "Старт внедрения -> Оператор техподдержки принимает тикеты и делает эскалацию "
                "-> Клиент подписывает акт -> Закрываем сделку"
            ),
            desired_formats=["mermaid"],
        )
    )
    support_nodes = [
        n
        for n in res.process_spec.nodes
        if n.type.value == "task" and ("поддерж" in n.label.lower() or "тикет" in n.label.lower())
    ]
    assert len(support_nodes) <= 1
    if support_nodes:
        support_id = support_nodes[0].id
        support_edges = [
            e for e in res.process_spec.edges if e.source == support_id or e.target == support_id
        ]
        assert support_edges
        assert all(getattr(e, "style", "solid") == "dashed" for e in support_edges)
    assert any(
        ("поддерж" in x.lower() or "тикет" in x.lower() or "sla" in x.lower())
        for x in res.process_spec.exceptions
    )


def test_support_step_not_unreachable() -> None:
    res = analyze(
        ProcessInput(
            process_text=(
                "Старт внедрения -> Оператор техподдержки принимает тикеты и делает эскалацию "
                "-> Клиент подписывает акт -> Бухгалтерия закрывает сделку"
            ),
            desired_formats=["mermaid"],
        )
    )
    support_nodes = [
        n
        for n in res.process_spec.nodes
        if n.type.value == "task" and ("поддерж" in n.label.lower() or "тикет" in n.label.lower())
    ]
    if support_nodes:
        support_id = support_nodes[0].id
        outgoing = [e for e in res.process_spec.edges if e.source == support_id]
        incoming = [e for e in res.process_spec.edges if e.target == support_id]
        assert outgoing and incoming
        assert all(getattr(e, "style", "solid") == "dashed" for e in outgoing + incoming)
        assert not any(
            i.code == "UNREACHABLE_NODE" and support_id in i.message
            for i in res.validation_report.issues
        )
        mermaid = next(d.code for d in res.diagrams if getattr(d, "type", None) == "mermaid")
        assert "-.->" in mermaid
    else:
        # Alternative acceptable shape: support moved fully to exceptions
        assert any(
            "поддерж" in x.lower() or "sla" in x.lower() for x in res.process_spec.exceptions
        )


def test_reindex_no_gaps_and_edges_remapped() -> None:
    fixture = Path(__file__).parent / "fixtures" / "base_process.txt"
    text = fixture.read_text(encoding="utf-8")
    res = analyze(ProcessInput(process_text=text, desired_formats=["mermaid"]))
    node_ids = {n.id for n in res.process_spec.nodes}
    assert all(e.source in node_ids and e.target in node_ids for e in res.process_spec.edges)
    task_nums = sorted(
        {
            int(n.id[1:4])
            for n in res.process_spec.nodes
            if n.type.value == "task" and n.id.startswith("N") and n.id not in {"N_START", "N_END"}
        }
    )
    gw_nums = sorted(
        {
            int(n.id[1:4])
            for n in res.process_spec.nodes
            if n.type.value == "gateway" and n.id.startswith("G")
        }
    )
    if task_nums:
        assert task_nums == list(range(1, task_nums[-1] + 1))
    if gw_nums:
        assert gw_nums == list(range(1, gw_nums[-1] + 1))
    assert isinstance(res.run_trace.get("id_mapping"), dict)


def test_reindex_opportunities_step_ids_remapped() -> None:
    fixture = Path(__file__).parent / "fixtures" / "base_process.txt"
    text = fixture.read_text(encoding="utf-8")
    res = analyze(ProcessInput(process_text=text, desired_formats=["mermaid"]))
    node_ids = {n.id for n in res.process_spec.nodes}
    for opp in res.automation_opportunities:
        for sid in opp.related_step_ids:
            assert sid in node_ids


def test_exceptions_normalized_with_actor_prefix() -> None:
    base = "Клиент оставляет заявку -> менеджер отправляет КП -> клиент оплачивает"
    answers = (
        "Исключения:\n"
        "- возврат оплаты по неверным реквизитам\n"
        "- отказ клиента после встречи\n"
        "- жалоба по SLA и эскалация"
    )
    res = analyze_refined(base_text=base, answers_text=answers)
    assert res.process_spec.exceptions
    for item in res.process_spec.exceptions:
        assert item.startswith(
            (
                "Клиент",
                "Оператор",
                "Оператор техподдержки",
                "Менеджер",
                "Юрист",
                "Бухгалтерия",
                "Администратор",
                "Руководитель",
            )
        )


def test_critical_steps_extraction_and_fallback() -> None:
    fixture_dir = Path(__file__).parent / "fixtures"
    base = (fixture_dir / "base_process.txt").read_text(encoding="utf-8")
    answers = (fixture_dir / "answers.txt").read_text(encoding="utf-8")
    refined = analyze_refined(base_text=base, answers_text=answers)
    assert len(refined.process_spec.critical_steps) >= 6
    fallback = analyze(ProcessInput(process_text=base, desired_formats=["mermaid"]))
    assert len(fallback.process_spec.critical_steps) >= 6


def test_timings_present() -> None:
    res = analyze(
        ProcessInput(process_text="Клиент -> Менеджер -> Бухгалтерия", desired_formats=["mermaid"])
    )
    timings = res.run_trace.get("timings_ms") or {}
    for key in [
        "build_spec",
        "parse",
        "validate_spec",
        "suggest_opportunities",
        "render_mermaid",
        "build_markdown_strings",
    ]:
        assert key in timings


def test_backlog_markdown_step_ids_match_process_spec_nodes() -> None:
    fixture_dir = Path(__file__).parent / "fixtures"
    base = (fixture_dir / "base_process.txt").read_text(encoding="utf-8")
    answers = (fixture_dir / "answers.txt").read_text(encoding="utf-8")
    res = analyze_refined(base_text=base, answers_text=answers)
    node_ids = {n.id for n in res.process_spec.nodes}
    backlog_ids = set(re.findall(r"\b(?:N|G)\d{3}[AB]?\b", res.automation_backlog_md))
    assert backlog_ids
    assert backlog_ids.issubset(node_ids)


def test_rules_section_not_lost_after_overlay() -> None:
    answers = (
        "Правила КП:\n"
        "- КП готовится по шаблону и согласуется с менеджером.\n"
        "- Договор считается согласован, если версия в CRM отмечена как согласованная.\n"
        "- Счёт выставляется только после согласования договора."
    )
    res = analyze_refined(
        base_text="Клиент оставляет заявку -> Менеджер готовит КП -> Юрист согласует договор",
        answers_text=answers,
    )
    rules = " | ".join(res.process_spec.rules).lower()
    assert res.process_spec.rules
    assert "кп" in rules
    assert "crm" in rules or "согласован" in rules
    assert "сч" in rules


def test_rules_extracted_from_answers_section() -> None:
    answers_text = (
        "Правила КП:\n"
        "- Шаблон + версия в CRM\n"
        "- Скидки до 10% — менеджер; >10% — админ\n"
        "- Срок действия КП 7 дней\n"
    )
    res = analyze_refined(
        base_text="Клиент оставляет заявку -> Менеджер готовит КП -> Юрист согласует договор",
        answers_text=answers_text,
    )
    assert res.process_spec.rules
    assert len(res.process_spec.rules) >= 3
    joined = " | ".join(res.process_spec.rules).lower()
    assert "шаблон" in joined and "crm" in joined
    assert "скид" in joined and "админ" in joined
    assert "срок действия" in joined and "7" in joined


def test_rules_present_before_render_and_opps() -> None:
    res = analyze_refined(
        base_text="Клиент оставляет заявку -> Менеджер готовит КП -> Юрист согласует договор",
        answers_text=(
            "Правила КП:\n"
            "- Шаблон + версия в CRM\n"
            "- Скидки до 10% — менеджер; >10% — админ\n"
            "- Срок действия КП 7 дней\n"
        ),
    )
    assert res.process_spec.rules
    assert "Шаблон" in " ".join(res.process_spec.rules)
    assert "## Rules" in res.process_spec_md
    rules_block = res.process_spec_md.split("## Rules", 1)[1].split("##", 1)[0]
    assert "Не выделены." not in rules_block


def test_rules_not_overwritten_to_empty() -> None:
    spec = ProcessSpec(
        name="Test",
        start_node_id="N_START",
        end_node_id="N_END",
        nodes=[
            ProcessNode(id="N_START", type=NodeType.start, label="Start"),
            ProcessNode(id="N_END", type=NodeType.end, label="End"),
        ],
        edges=[],
        rules=["R1"],
    )
    out = _overlay_answers_metadata(
        copy.deepcopy(spec),
        "SLA:\n- Первый ответ 2 раб. часа\nПриоритет:\n- P2\nВходные данные:\n- Номер заявки",
    )
    assert out.rules == ["R1"]


def test_rules_not_overwritten() -> None:
    spec = ProcessSpec(
        name="Test",
        start_node_id="N_START",
        end_node_id="N_END",
        nodes=[
            ProcessNode(id="N_START", type=NodeType.start, label="Start"),
            ProcessNode(id="N_END", type=NodeType.end, label="End"),
        ],
        edges=[],
        rules=["Шаблон + версия в CRM"],
    )
    _safe_fill_rules(spec, "Правила КП:\n- Другая строка")
    _rebalance_rules_inputs(spec)
    _safe_augment_rules_from_answers(
        spec,
        "Правила КП:\n- Скидки до 10% — менеджер; >10% — админ\n- Срок действия КП 7 дней",
    )
    _rebalance_rules_inputs(spec)
    assert spec.rules == ["Шаблон + версия в CRM"]


def test_safe_fill_rules_does_not_override_existing() -> None:
    spec = ProcessSpec(
        name="Test",
        start_node_id="N_START",
        end_node_id="N_END",
        nodes=[
            ProcessNode(id="N_START", type=NodeType.start, label="Start"),
            ProcessNode(id="N_END", type=NodeType.end, label="End"),
        ],
        edges=[],
        rules=["R1"],
    )
    _safe_fill_rules(spec, "Правила КП:\n- Шаблон + версия в CRM")
    assert spec.rules == ["R1"]


def test_safe_fill_rules_extracts_from_rules_section() -> None:
    spec = ProcessSpec(
        name="Test",
        start_node_id="N_START",
        end_node_id="N_END",
        nodes=[
            ProcessNode(id="N_START", type=NodeType.start, label="Start"),
            ProcessNode(id="N_END", type=NodeType.end, label="End"),
        ],
        edges=[],
    )
    _safe_fill_rules(
        spec,
        (
            "Правила КП:\n"
            "- Шаблон + версия в CRM\n"
            "- Скидки до 10% — менеджер; >10% — админ\n"
            "- Срок действия КП 7 дней\n"
            "SLA:\n"
            "- Первый ответ 2 раб. часа\n"
        ),
    )
    assert len(spec.rules) >= 3
    joined = " | ".join(spec.rules).lower()
    assert "шаблон" in joined
    assert "crm" in joined
    assert "скид" in joined


def test_safe_fill_rules_keyword_fallback() -> None:
    spec = ProcessSpec(
        name="Test",
        start_node_id="N_START",
        end_node_id="N_END",
        nodes=[
            ProcessNode(id="N_START", type=NodeType.start, label="Start"),
            ProcessNode(id="N_END", type=NodeType.end, label="End"),
        ],
        edges=[],
    )
    _safe_fill_rules(
        spec,
        (
            "Приоритеты:\n- P1 15 минут\n"
            "Шаблон КП хранится в CRM\n"
            "Нестандартные условия договора согласуются с руководителем\n"
            "Версия в CRM должна быть согласована\n"
            "SLA первого ответа 2 часа\n"
        ),
    )
    assert spec.rules
    joined = " | ".join(spec.rules).lower()
    assert "шаблон" in joined
    assert "договор" in joined
    assert "версия" in joined
    assert not any("p1" in x.lower() for x in spec.rules)


def test_pdn_moves_to_inputs_not_rules() -> None:
    spec = ProcessSpec(
        name="Test",
        start_node_id="N_START",
        end_node_id="N_END",
        nodes=[
            ProcessNode(id="N_START", type=NodeType.start, label="Start"),
            ProcessNode(id="N_END", type=NodeType.end, label="End"),
        ],
        edges=[],
        rules=["Согласие ПДн (если нужно)"],
    )
    _rebalance_rules_inputs(spec)
    assert spec.rules == []
    assert any("пдн" in x.lower() for x in spec.inputs)


def test_rules_augment_from_answers() -> None:
    res = analyze_refined(
        base_text="Клиент оставляет заявку -> Менеджер готовит КП -> Юрист согласует договор",
        answers_text=(
            "Правила КП:\n"
            "- Шаблон + версия в CRM\n"
            "- Скидки до 10% — менеджер; >10% — админ\n"
            "- Срок действия КП 7 дней\n"
        ),
    )
    assert res.process_spec.rules
    joined = " | ".join(res.process_spec.rules).lower()
    assert "шаблон" in joined and "crm" in joined
    assert "скид" in joined and "админ" in joined
    assert "срок действия" in joined


def test_rules_do_not_override_existing() -> None:
    spec = ProcessSpec(
        name="Test",
        start_node_id="N_START",
        end_node_id="N_END",
        nodes=[
            ProcessNode(id="N_START", type=NodeType.start, label="Start"),
            ProcessNode(id="N_END", type=NodeType.end, label="End"),
        ],
        edges=[],
        rules=["Шаблон + версия в CRM"],
    )
    _safe_augment_rules_from_answers(
        spec,
        ("Правила КП:\n- Шаблон + версия в CRM\n- Скидки до 10% — менеджер; >10% — админ\n"),
    )
    assert spec.rules == ["Шаблон + версия в CRM"]


def test_support_source_ref_prefers_base_process_text_not_priority_answers() -> None:
    res = analyze_refined(
        base_text=(
            "Старт внедрения -> Оператор техподдержки принимает тикеты и при риске SLA "
            "делает эскалацию -> Клиент подписывает акт -> Бухгалтерия закрывает сделку"
        ),
        answers_text=("Приоритеты:\n- P1 — 15 минут\n- P2 — 2 часа\n- P3 — 1 день\n- P4 — 3 дня\n"),
    )
    support_node = next(
        n
        for n in res.process_spec.nodes
        if n.type.value == "task" and ("поддерж" in n.label.lower() or "тикет" in n.label.lower())
    )
    assert support_node.sources
    quote = support_node.sources[0].quote.lower()
    assert ("sla" in quote) or ("тикет" in quote) or ("эскалац" in quote)
    assert not any(p in quote for p in ["p1", "p2", "p3", "p4"])


def test_exceptions_cleanup_dedupe_no_double_actor() -> None:
    res = analyze_refined(
        base_text="Старт внедрения -> Клиент подписывает акт -> Бухгалтерия закрывает сделку",
        answers_text=(
            "Исключения:\n"
            "- Поддержка/SLA: Оператор техподдержки Техподдержки принимает тикет и делает эскалацию\n"
            "- Поддержка/SLA: Оператор техподдержки принимает тикет и делает эскалацию\n"
            "- Ошибка в реквизитах -> возврат оплаты"
        ),
    )
    joined = " | ".join(res.process_spec.exceptions)
    assert "Оператор техподдержки Техподдержки" not in joined
    assert not any(
        "->" in x or "→" in x or "⇒" in x or "➜" in x for x in res.process_spec.exceptions
    )
    norm_keys = {re.sub(r"[^a-zа-я0-9]+", "", x.lower()) for x in res.process_spec.exceptions}
    assert len(norm_keys) == len(res.process_spec.exceptions)


def test_sources_present_for_all_task_and_gateway_nodes_including_support() -> None:
    res = analyze(
        ProcessInput(
            process_text=(
                "Старт внедрения -> Оператор техподдержки принимает тикеты и делает эскалацию "
                "-> Клиент подписывает акт -> Бухгалтерия закрывает сделку"
            ),
            desired_formats=["mermaid"],
        )
    )
    for n in res.process_spec.nodes:
        if n.type.value in {"task", "gateway"}:
            assert n.sources, f"{n.id} has no sources"
    for n in res.process_spec.nodes:
        if n.type.value == "task" and ("поддерж" in n.label.lower() or "тикет" in n.label.lower()):
            assert any(s.anchor for s in n.sources)


def test_support_not_duplicated_in_exceptions_when_step_exists() -> None:
    res = analyze(
        ProcessInput(
            process_text=(
                "Старт внедрения -> Оператор техподдержки принимает тикеты и делает эскалацию "
                "-> Клиент подписывает акт -> Бухгалтерия закрывает сделку"
            ),
            desired_formats=["mermaid"],
        )
    )
    support_node = next(
        (
            n
            for n in res.process_spec.nodes
            if n.type.value == "task"
            and ("поддерж" in n.label.lower() or "тикет" in n.label.lower())
        ),
        None,
    )
    assert support_node is not None

    def _key(x: str) -> str:
        return re.sub(r"[^a-zа-я0-9]+", "", x.lower())

    support_key = _key(support_node.label)
    assert not any(
        (_key(x) == support_key or support_key in _key(x) or _key(x) in support_key)
        and "support/sla работает параллельно основному процессу" not in x.lower()
        for x in res.process_spec.exceptions
    )

def test_rules_inferred_from_base_when_answers_have_no_rules_section() -> None:
    base = (
        "Менеджер готовит коммерческое предложение (КП) по шаблону и фиксирует версию в CRM -> "
        "Если клиент просит скидку > 10%, менеджер согласует скидку с Администратором; иначе отправляет КП -> "
        "Клиент подтверждает КП и присылает реквизиты -> Бухгалтерия выставляет счёт"
    )
    answers = (
        "Приоритет заявки (Pn):\n"
        "P2: бюджет 200–500k + ЛПР.\n\n"
        "Входные данные на старте:\n"
        "Имя, телефон, email\n"
        "Согласие ПДн (если нужно)\n"
    )
    res = analyze_refined(base_text=base, answers_text=answers)

    assert res.process_spec.rules, "rules should be inferred from base process text when missing in answers"
    joined = " | ".join(res.process_spec.rules).lower()
    assert any(k in joined for k in ["шаблон", "crm", "скидк", "счёт", "счет"])
    assert not any("пдн" in x.lower() for x in res.process_spec.rules)
