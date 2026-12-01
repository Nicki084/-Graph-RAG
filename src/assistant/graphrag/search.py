"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""
import json

import networkx as nx

from assistant.infra.grounding import find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase


def _node_id(entity_type: str, name: str) -> str:
    return f"{entity_type}:{name}"


def _find_anchors(question: str, kb: KnowledgeBase) -> list[str]:
    """Опорные сущности вопроса: коды и названия из словаря."""
    anchors: list[str] = []

    # Коды
    for code in find_codes(question):
        # Определяем тип кода по префиксу
        prefix = code.split("-")[0]
        type_map = {"AR": "Model", "BZ": "Model", "GS": "Model", "P": "Part", "E": "ErrorCode", "SP": "Procedure"}
        entity_type = type_map.get(prefix)
        if entity_type:
            node = _node_id(entity_type, code)
            if node in kb.graph:
                anchors.append(node)

    # Названия из словаря
    for entity_type, name in find_names(question, kb.vocabulary):
        node = _node_id(entity_type, name)
        if node in kb.graph:
            anchors.append(node)

    # Убираем дубликаты, сохраняя порядок
    seen = set()
    unique = []
    for a in anchors:
        if a not in seen:
            seen.add(a)
            unique.append(a)
    return unique


def _facts_for_paths(graph: nx.DiGraph, anchors: list[str]) -> list[tuple[str, str, str, dict]]:
    """Факты на путях между опорными сущностями (до 3 связей) + цепочки REPLACED_BY."""
    facts: list[tuple[str, str, str, dict]] = []
    seen = set()

    def add_fact(u, v, data):
        key = (u, v, data.get("type"))
        if key not in seen:
            seen.add(key)
            facts.append((u, v, data.get("type", "?"), data))

    # Все простые пути между парами якорей (направление игнорируем)
    undirected = graph.to_undirected()
    for i, a in enumerate(anchors):
        for b in anchors[i + 1:]:
            try:
                paths = list(nx.all_simple_paths(undirected, a, b, cutoff=3))
            except nx.NetworkXNoPath:
                continue
            for path in paths:
                for u, v in zip(path, path[1:], strict=False):
                    # Берём ребро в исходном направлении, если есть
                    if graph.has_edge(u, v):
                        add_fact(u, v, graph.edges[u, v])
                    elif graph.has_edge(v, u):
                        add_fact(v, u, graph.edges[v, u])

    # Цепочки REPLACED_BY от деталей на путях
    parts_on_paths = {n for f in facts for n in (f[0], f[1]) if graph.nodes[n].get("type") == "Part"}
    queue = list(parts_on_paths)
    visited = set(parts_on_paths)
    while queue:
        node = queue.pop(0)
        for _, target, data in graph.out_edges(node, data=True):
            if data.get("type") == "REPLACED_BY":
                add_fact(node, target, data)
                if target not in visited:
                    visited.add(target)
                    queue.append(target)

    return facts


def _facts_for_neighbourhood(graph: nx.DiGraph, anchor: str, depth: int = 2) -> list[tuple[str, str, str, dict]]:
    """Окрестность одной опорной сущности на глубину до `depth` связей."""
    facts = []
    seen = set()

    def add_fact(u, v, data):
        key = (u, v, data.get("type"))
        if key not in seen:
            seen.add(key)
            facts.append((u, v, data.get("type", "?"), data))

    # BFS в обе стороны
    frontier = {anchor}
    visited = {anchor}
    for _ in range(depth):
        next_frontier = set()
        for node in frontier:
            for u, v, data in graph.out_edges(node, data=True):
                add_fact(u, v, data)
                if v not in visited:
                    visited.add(v)
                    next_frontier.add(v)
            for u, v, data in graph.in_edges(node, data=True):
                add_fact(u, v, data)
                if u not in visited:
                    visited.add(u)
                    next_frontier.add(u)
        frontier = next_frontier

    # Цепочки REPLACED_BY от деталей
    parts = {n for f in facts for n in (f[0], f[1]) if graph.nodes[n].get("type") == "Part"}
    queue = list(parts)
    visited_parts = set(parts)
    while queue:
        node = queue.pop(0)
        for _, target, data in graph.out_edges(node, data=True):
            if data.get("type") == "REPLACED_BY":
                add_fact(node, target, data)
                if target not in visited_parts:
                    visited_parts.add(target)
                    queue.append(target)

    return facts


def _facts_to_text(facts: list[tuple[str, str, str, dict]], graph: nx.DiGraph) -> str:
    """Пронумерованный список фактов вида `E-17 -INDICATES-> пусковое реле`."""
    lines = []
    for i, (u, v, rel_type, _) in enumerate(facts, 1):
        u_name = graph.nodes[u].get("name", u)
        v_name = graph.nodes[v].get("name", v)
        lines.append(f"{i}. {u_name} -{rel_type}-> {v_name}")
    return "\n".join(lines)


def _sources_from_facts(facts, graph: nx.DiGraph) -> list[str]:
    """Документы-источники из рёбер фактов."""
    sources = set()
    for _u, _v, _, data in facts:
        for src in data.get("sources", []):
            # Источник — chunk_id вида "manual_AR-210.md#0"; берём doc_id
            doc = src.split("#")[0]
            sources.add(doc)
    return sorted(sources)

def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    # TODO: опорные сущности, отбор фактов, запрос к модели, источники
    anchors = _find_anchors(question, kb)

    # Если в вопросе есть код, которого нет в графе — отказ без вызова модели
    codes_in_question = find_codes(question)
    for code in codes_in_question:
        prefix = code.split("-")[0]
        type_map = {"AR": "Model", "BZ": "Model", "GS": "Model", "P": "Part", "E": "ErrorCode", "SP": "Procedure"}
        entity_type = type_map.get(prefix)
        if entity_type and _node_id(entity_type, code) not in kb.graph:
            return Answer(text="в базе знаний не найдено", refused=True)

    if not anchors:
        return Answer(text="в базе знаний не найдено", refused=True)

    if len(anchors) >= 2:
        facts = _facts_for_paths(kb.graph, anchors)
    else:
        facts = _facts_for_neighbourhood(kb.graph, anchors[0], depth=2)

    if not facts:
        return Answer(text="в базе знаний не найдено", refused=True)

    facts_text = _facts_to_text(facts, kb.graph)
    # Ограничение 8000 символов
    if len(facts_text) > 8000:
        facts_text = facts_text[:8000]

    prompt = f"""Ответь на вопрос, используя ТОЛЬКО факты из списка ниже. Не придумывай ничего.

Вопрос: {question}

Факты:
{facts_text}

Если в фактах есть замена детали (REPLACED_BY), назови последнюю деталь цепочки.
Ответь кратко."""

    response = llm.chat([{"role": "user", "content": prompt}])
    answer_text = response.content.strip()

    sources = _sources_from_facts(facts, kb.graph)
    facts_list = [line for line in facts_text.split("\n") if line.strip()]

    return Answer(text=answer_text, sources=sources, facts=facts_list, refused=False)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    # TODO: частичные ответы по сводкам, объединение
    if not kb.communities:
        return Answer(text="в базе знаний не найдено", refused=True)

    # Шаг map: частичный ответ по каждой сводке
    partials = []
    for community in kb.communities:
        if not community.summary:
            continue
        prompt = f"""Вопрос: {question}

Сводка сообщества:
{community.summary}

Если сводка помогает ответить на вопрос, дай частичный ответ и оценку полезности от 0 до 10.
Верни JSON: {{"answer": "...", "score": N}}"""

        try:
            response = llm.chat([{"role": "user", "content": prompt}], json_schema=MAP_SCHEMA)
            raw = response.content
            if "```" in raw:
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            data = json.loads(raw)
            if isinstance(data, dict) and isinstance(data.get("answer"), str) and isinstance(data.get("score"), int):
                if data["score"] > 0:
                    partials.append(data["answer"])
        except (json.JSONDecodeError, TypeError, AttributeError, IndexError):
            continue  # нечитаемый частичный ответ пропускаем

    if not partials:
        return Answer(text="в базе знаний не найдено", refused=True)

    # Шаг reduce: объединяем частичные ответы
    combined = "\n".join(f"- {p}" for p in partials)
    prompt = f"""Вопрос: {question}

Частичные ответы по сводкам сообществ:
{combined}

Объедини их в один связный ответ на вопрос. Если ответы противоречат друг другу, укажи это."""

    response = llm.chat([{"role": "user", "content": prompt}])
    answer_text = response.content.strip()

    sources = [f"community_{c.community_id}" for c in kb.communities if c.summary]
    return Answer(text=answer_text, sources=sources, refused=False)
