"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""
import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep


def _part_id_in_text(part_id: str, text: str) -> bool:
    """Встречается ли номер детали в тексте (в любом регистре)."""
    return part_id.lower() in text.lower()


def _number_in_text(number: int, text: str) -> bool:
    """Встречается ли число в тексте как отдельное слово."""
    return re.search(rf"\b{number}\b", text) is not None


def _check_answer_consistency(answer: str, question: str, tool_results: list[dict]) -> bool:
    """FR-10: каждый код, цена и остаток в ответе должны встречаться в вопросе или результатах."""
    # Собираем все тексты, с которыми можно сверяться
    allowed_text = question + " " + " ".join(json.dumps(r, ensure_ascii=False) for r in tool_results)

    # Ищем в ответе коды (P-XXXX, E-XX, AR-XXX и т.д.)
    codes = re.findall(r"\b[A-ZА-Я]{1,2}-\d{2,4}[A-Z]?\b", answer)
    for code in codes:
        if code not in allowed_text:
            return False

    # Ищем числа (цены, остатки)
    numbers = re.findall(r"\b\d+\b", answer)
    for num in numbers:
        if not re.search(rf"\b{num}\b", allowed_text):
            return False

    return True

def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    # TODO: цикл, проверки аргументов, повторы, подтверждение, проверка итогового ответа
    messages = [
        {
            "role": "system",
            "content": (
                "Ты — ассистент диспетчера сервисной службы. Отвечай на вопросы, используя инструменты. "
                "Сначала ищи информацию в базе знаний (search_knowledge), затем проверяй данные в ERP "
                "(check_stock, get_price). Не выдумывай номера деталей, цены и остатки — бери их из инструментов. "
                "Для создания заказа нужен номер детали, склад, количество и модель. "
                "Если данных не хватает, задай уточняющий вопрос."
            ),
        },
        {"role": "user", "content": question},
    ]

    steps: list[ToolStep] = []
    tool_results: list[dict] = []
    sources: list[str] = []
    pending_action: dict | None = None
    needs_confirmation = False
    call_cache: dict[tuple[str, str], dict] = {}
    any_refused = False

    for _ in range(max_steps):
        try:
            response = llm.chat(messages, tools=TOOL_SCHEMAS)
        except Exception as exc:
            return AgentResult(
                answer=f"Ошибка при обращении к модели: {exc}",
                steps=steps,
                refused=True,
            )

        # Финальный ответ (модель не вызвала инструмент)
        if not response.tool_calls:
            final_answer = response.content.strip()

            # FR-10: сверка ответа
            if not _check_answer_consistency(final_answer, question, tool_results):
                messages.append({"role": "assistant", "content": final_answer})
                messages.append({
                    "role": "user",
                    "content": (
                        "Твой ответ содержит коды, цены или остатки, которых нет в вопросе "
                        "или результатах инструментов. Исправь ответ, используя только проверенные данные."
                    ),
                })
                try:
                    fix_response = llm.chat(messages, tools=TOOL_SCHEMAS)
                    final_answer = fix_response.content.strip()
                    if not _check_answer_consistency(final_answer, question, tool_results):
                        return AgentResult(
                            answer="в базе знаний не найдено",
                            steps=steps,
                            sources=sources,
                            refused=True,
                        )
                except Exception:
                    return AgentResult(
                        answer="в базе знаний не найдено",
                        steps=steps,
                        sources=sources,
                        refused=True,
                    )

            refused = any_refused and ("не найдено" in final_answer.lower() or not tool_results)

            return AgentResult(
                answer=final_answer,
                steps=steps,
                sources=sources,
                refused=refused,
                needs_confirmation=needs_confirmation,
                pending_action=pending_action,
            )

        # Обрабатываем вызовы инструментов
        messages.append(response.as_message())

        for call in response.tool_calls:
            tool_name = call.name
            args = call.arguments

            if tool_name not in tools:
                step = ToolStep(tool=tool_name, args=args, error="неизвестный инструмент")
                steps.append(step)
                messages.append(tool_message(call, {"error": "неизвестный инструмент"}))
                continue

            if "_raw" in args:
                step = ToolStep(tool=tool_name, args=args, error="нечитаемые аргументы")
                steps.append(step)
                messages.append(tool_message(call, {"error": "нечитаемые аргументы"}))
                continue

            part_id = args.get("part_id")
            if part_id:
                previous_text = question + " " + " ".join(
                    json.dumps(r, ensure_ascii=False) for r in tool_results
                )
                if not _part_id_in_text(part_id, previous_text):
                    step = ToolStep(
                        tool=tool_name,
                        args=args,
                        error="номер детали не встречается в вопросе или предыдущих результатах",
                    )
                    steps.append(step)
                    messages.append(tool_message(
                        call,
                        {"error": "номер детали не встречается в вопросе. Сначала вызови search_knowledge."},
                    ))
                    continue

            if tool_name == "create_service_order":
                qty = args.get("qty")
                if qty is not None and not _number_in_text(qty, question):
                    return AgentResult(
                        answer=f"Уточните количество деталей {args.get('part_id', '')} для заказа.",
                        steps=steps,
                        sources=sources,
                        refused=False,
                        needs_confirmation=False,
                        pending_action=None,
                    )

                if not confirm:
                    needs_confirmation = True
                    pending_action = {"tool": "create_service_order", "args": args}
                    return AgentResult(
                        answer="Заказ подготовлен. Требуется подтверждение.",
                        steps=steps,
                        sources=sources,
                        refused=False,
                        needs_confirmation=True,
                        pending_action=pending_action,
                    )

            # Кеш повторных вызовов (FR-7)
            cache_key = (tool_name, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if cache_key in call_cache:
                result = call_cache[cache_key]
                step = ToolStep(tool=tool_name, args=args, result=result)
                steps.append(step)
                tool_results.append(result)
                if isinstance(result, dict) and result.get("refused"):
                    any_refused = True
                messages.append(tool_message(call, result))
                continue

            # Выполнение с повторами для ErpUnavailable (FR-8)
            result = None
            error = None
            for attempt in range(3):
                try:
                    result = tools[tool_name](**args)
                    break
                except ErpUnavailable as exc:
                    if attempt == 2:
                        error = f"ERP недоступна после трёх попыток: {exc}"
                        break
                    continue
                except Exception as exc:
                    error = str(exc)
                    break

            if error:
                step = ToolStep(tool=tool_name, args=args, error=error)
                steps.append(step)
                messages.append(tool_message(call, {"error": error}))
            else:
                step = ToolStep(tool=tool_name, args=args, result=result)
                steps.append(step)
                tool_results.append(result)
                call_cache[cache_key] = result
                if isinstance(result, dict) and result.get("refused"):
                    any_refused = True
                if isinstance(result, dict) and "sources" in result:
                    sources.extend(result["sources"])
                messages.append(tool_message(call, result))

    # Лимит шагов исчерпан
    return AgentResult(
        answer="Не удалось завершить за отведённое число шагов. Вот что удалось узнать: "
        + (steps[-1].result.get("answer", "") if steps and steps[-1].result else "нет данных"),
        steps=steps,
        sources=list(set(sources)),
        refused=False,
    )