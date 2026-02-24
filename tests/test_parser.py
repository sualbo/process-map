from processmap_agent.application.parser import (
    _invert_condition_text,
    _normalize_label,
    parse_process_text,
)
from processmap_agent.domain.models import ProcessInput


def test_parse_linear_steps() -> None:
    inp = ProcessInput(process_text="A -> B -> C", roles=[])
    spec = parse_process_text(inp)
    tasks = [n for n in spec.nodes if n.type.value == "task"]
    assert len(tasks) == 3
    assert spec.start_node_id == "N_START"
    assert spec.end_node_id == "N_END"
    assert all(t.sources for t in tasks)


def test_parse_if_then_else_without_placeholder_nodes() -> None:
    inp = ProcessInput(
        process_text="Если клиент оплатил то отгрузить заказ иначе отправить напоминание"
    )
    spec = parse_process_text(inp)
    labels = [n.label for n in spec.nodes]
    assert "Условие выполнено" not in labels
    assert "Иначе" not in labels
    assert "Слияние веток" not in labels
    gateway_nodes = [n for n in spec.nodes if n.type.value == "gateway"]
    assert gateway_nodes
    gateway = gateway_nodes[0]
    outgoing = [e for e in spec.edges if e.source == gateway.id]
    assert len(outgoing) >= 2
    assert any((e.condition or "").startswith("Да:") for e in outgoing)
    assert any((e.condition or "").startswith("Нет:") for e in outgoing)


def test_plain_if_phrase_does_not_create_placeholder_gateway() -> None:
    inp = ProcessInput(process_text="Менеджер отправляет уведомление, если нужно")
    spec = parse_process_text(inp)
    labels = [n.label for n in spec.nodes]
    assert "Условие выполнено" not in labels
    assert "Иначе" not in labels
    assert "Слияние веток" not in labels
    assert not [n for n in spec.nodes if n.type.value == "gateway"]


def test_role_prefix_assignment() -> None:
    inp = ProcessInput(process_text="Менеджер: звонит клиенту -> Юрист: согласует договор")
    spec = parse_process_text(inp)
    tasks = [n for n in spec.nodes if n.type.value == "task"]
    assert tasks[0].role == "Менеджер"
    assert tasks[1].role == "Юрист"


def test_if_else_parsing() -> None:
    spec_if = parse_process_text(ProcessInput(process_text="Если A то X иначе Y"))
    labels_if = [n.label for n in spec_if.nodes]
    assert "Условие выполнено" not in labels_if
    assert "Иначе" not in labels_if
    assert "Слияние веток" not in labels_if
    assert [n for n in spec_if.nodes if n.type.value == "gateway"]

    spec_plain = parse_process_text(
        ProcessInput(process_text="Если нужно, менеджер уточняет данные")
    )
    assert not [n for n in spec_plain.nodes if n.type.value == "gateway"]


def test_if_then_else_no_condition_not_same_as_yes() -> None:
    spec = parse_process_text(
        ProcessInput(process_text="Если бюджет подтвержден то назначить встречу иначе отказ")
    )
    gw = next(n for n in spec.nodes if n.type.value == "gateway")
    outgoing = [e for e in spec.edges if e.source == gw.id]
    assert len(outgoing) >= 2
    yes_cond = next((e.condition for e in outgoing if (e.condition or "").startswith("Да:")), "")
    no_cond = next((e.condition for e in outgoing if (e.condition or "").startswith("Нет:")), "")
    assert yes_cond and no_cond
    assert yes_cond != no_cond


def test_no_condition_label_not_same_as_yes() -> None:
    spec = parse_process_text(
        ProcessInput(process_text="Если бюджет подтвержден то назначить встречу иначе отказ")
    )
    gw = next(n for n in spec.nodes if n.type.value == "gateway")
    outgoing = [e for e in spec.edges if e.source == gw.id]
    yes_cond = next((e.condition for e in outgoing if (e.condition or "").startswith("Да:")), "")
    no_cond = next((e.condition for e in outgoing if (e.condition or "").startswith("Нет:")), "")
    assert no_cond.startswith("Нет:")
    assert no_cond != yes_cond


def test_if_comma_else_parsed() -> None:
    spec = parse_process_text(
        ProcessInput(process_text="Если скидка >10%, согласовать скидку; иначе отправить КП")
    )
    gateways = [n for n in spec.nodes if n.type.value == "gateway"]
    assert gateways
    outgoing = [e for e in spec.edges if e.source == gateways[0].id]
    assert len(outgoing) >= 2


def test_invert_condition_budget() -> None:
    assert _invert_condition_text("бюджет < 200000") == "Бюджет ≥ 200000"


def test_invert_condition_discount() -> None:
    assert _invert_condition_text("скидка > 10%") == "Скидка ≤ 10%"


def test_invert_condition_or_clauses() -> None:
    assert _invert_condition_text("бюджет < 200000 или нет ЛПР") == "Бюджет ≥ 200000 и ЛПР есть"


def test_no_condition_fallback_to_else() -> None:
    spec = parse_process_text(
        ProcessInput(
            process_text="Если клиент заинтересован то назначить встречу иначе отправить КП"
        )
    )
    gw = next(n for n in spec.nodes if n.type.value == "gateway")
    outgoing = [e for e in spec.edges if e.source == gw.id]
    no_cond = next((e.condition for e in outgoing if (e.condition or "").startswith("Нет:")), "")
    assert no_cond == "Нет: иначе"


def test_terminal_branch_goes_to_end() -> None:
    spec = parse_process_text(
        ProcessInput(
            process_text="Если бюджет подтвержден то назначить встречу иначе отказ -> Менеджер оформляет договор"
        )
    )
    end_id = spec.end_node_id
    reject_node = next(n for n in spec.nodes if "отказ" in n.label.lower())
    reject_outgoing = [e for e in spec.edges if e.source == reject_node.id]
    assert reject_outgoing
    assert all(e.target == end_id for e in reject_outgoing)


def test_role_leading_actor() -> None:
    spec = parse_process_text(ProcessInput(process_text="Менеджер звонит клиенту"))
    task = next(n for n in spec.nodes if n.type.value == "task")
    assert task.role == "Менеджер"


def test_multiactor_split() -> None:
    spec = parse_process_text(
        ProcessInput(process_text="Клиент оплачивает счёт; бухгалтерия проверяет оплату")
    )
    tasks = [n for n in spec.nodes if n.type.value == "task"]
    assert len(tasks) == 2
    assert tasks[0].role == "Клиент"
    assert tasks[1].role == "Бухгалтерия"


def test_exceptions_not_arrow_chain() -> None:
    spec = parse_process_text(
        ProcessInput(process_text="Клиент оставляет заявку -> менеджер готовит КП -> отказ клиента")
    )
    assert not any("->" in x or "→" in x or "⇒" in x or "➜" in x for x in spec.exceptions)


def test_exceptions_not_in_steps_when_appended() -> None:
    text = (
        "Клиент оставляет заявку -> менеджер проводит квалификацию -> менеджер отправляет КП\n"
        "Отказ клиента после просрочки ответа\n"
        "Жалоба клиента по SLA"
    )
    spec = parse_process_text(ProcessInput(process_text=text))
    task_labels = [n.label.lower() for n in spec.nodes if n.type.value == "task"]
    assert not any("жалоба" in x or "просроч" in x for x in task_labels)
    assert any("жалоба" in x.lower() or "просроч" in x.lower() for x in spec.exceptions)


def test_postfix_exception_lines_not_steps() -> None:
    test_exceptions_not_in_steps_when_appended()


def test_normalize_label_punctuation() -> None:
    assert _normalize_label("нет ЛПР,?") == "Нет ЛПР?"
    assert _normalize_label("нет ЛПР??") == "Нет ЛПР?"
