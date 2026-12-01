"""Инструменты агента. Требование FR-6."""
import re
from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

# Регулярка для проверки номера детали (P-1042 или P-1042B)
PART_ID_RE = re.compile(r"^P-\d{4}[A-Z]?$")

# Допустимые склады (из data.md)
WAREHOUSES = ("Москва", "Санкт-Петербург", "Казань", "Новосибирск")

# Описания пяти инструментов в формате function calling:
# search_knowledge, summarize_topic, check_stock, get_price, create_service_order.
# TODO: заполните список. У параметра warehouse четыре склада задаются перечислением.
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Поиск фактов по базе знаний (граф знаний). Возвращает ответ, факты и источники.",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string", "description": "Вопрос пользователя"}},
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_topic",
            "description": "Обзорный ответ по сводкам сообществ графа знаний.",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string", "description": "Обзорный вопрос"}},
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": "Проверить остаток детали на складе и признак снятия с производства.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {"type": "string", "description": "Номер детали, например P-1042 или P-1042B"},
                    "warehouse": {
                        "type": "string",
                        "enum": list(WAREHOUSES),
                        "description": "Название склада",
                    },
                },
                "required": ["part_id", "warehouse"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_price",
            "description": "Узнать цену детали в рублях и признак снятия с производства.",
            "parameters": {
                "type": "object",
                "properties": {"part_id": {"type": "string", "description": "Номер детали"}},
                "required": ["part_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_service_order",
            "description": "Создать заказ детали. Требуется подтверждение человека.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {"type": "string", "description": "Номер детали"},
                    "warehouse": {"type": "string", "enum": list(WAREHOUSES)},
                    "qty": {"type": "integer", "description": "Количество (больше нуля)"},
                    "model": {"type": "string", "description": "Модель оборудования"},
                },
                "required": ["part_id", "warehouse", "qty", "model"],
            },
        },
    },
]

def _check_part_id(part_id: str) -> str | None:
    """Возвращает ошибку, если номер детали невалиден."""
    normalized = normalize_code(part_id)
    if normalized is None or not PART_ID_RE.match(normalized):
        return f"неверный номер детали: {part_id}"
    return None

def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """
    # TODO: пять функций поверх local_search, global_search и клиента ERP
    def search_knowledge(question: str) -> dict:
        answer = local_search(question, kb, llm)
        return {
            "answer": answer.text,
            "facts": answer.facts,
            "sources": answer.sources,
            "refused": answer.refused,
        }

    def summarize_topic(question: str) -> dict:
        answer = global_search(question, kb, llm)
        return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

    def check_stock(part_id: str, warehouse: str) -> dict:
        err = _check_part_id(part_id)
        if err:
            return {"error": err}
        if warehouse not in WAREHOUSES:
            return {"error": f"неизвестный склад: {warehouse}"}
        try:
            data = erp.get_stock(part_id, warehouse)  # <-- get_stock, не check_stock
            return data
        except ErpNotFound:
            return {"error": f"деталь {part_id} не найдена в ERP"}
        except ErpRejected as exc:
            return {"error": f"ERP отклонила запрос: {exc}"}
        # ErpUnavailable пробрасывается дальше — агент сделает повторы (FR-8)

    def get_price(part_id: str) -> dict:
        err = _check_part_id(part_id)
        if err:
            return {"error": err}
        try:
            return erp.get_price(part_id)  # <-- уже правильно
        except ErpNotFound:
            return {"error": f"деталь {part_id} не найдена в ERP"}
        except ErpRejected as exc:
            return {"error": f"ERP отклонила запрос: {exc}"}

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        err = _check_part_id(part_id)
        if err:
            return {"error": err}
        if warehouse not in WAREHOUSES:
            return {"error": f"неизвестный склад: {warehouse}"}
        if not isinstance(qty, int) or qty <= 0:
            return {"error": "количество должно быть целым числом больше нуля"}
        try:
            return erp.create_order(part_id, warehouse, qty, model)  # <-- уже правильно
        except ErpNotFound:
            return {"error": f"деталь {part_id} не найдена в ERP"}
        except ErpRejected as exc:
            return {"error": f"ERP отклонила заказ: {exc}"}

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
