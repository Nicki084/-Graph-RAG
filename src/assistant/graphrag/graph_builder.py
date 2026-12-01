"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    # TODO: узлы, рёбра с весами, проверка схемы, разбор встречных замен
    graph = nx.DiGraph()

    # Узлы и рёбра с весами
    # Ключ ребра: (subject_node_id, rel_type, object_node_id)
    edge_data: dict[tuple[str, str, str], dict] = {}

    for result in results:
        chunk_id = result.chunk_id

        # Добавление узлов
        for entity in result.entities:
            node_id = entity.node_id
            if node_id not in graph:
                graph.add_node(
                    node_id,
                    type=entity.type,
                    name=entity.name,
                    sources=[],
                )
            if chunk_id not in graph.nodes[node_id]["sources"]:
                graph.nodes[node_id]["sources"].append(chunk_id)

        # Собираем рёбра
        for relation in result.relations:
            if not relation.matches_schema():
                continue

            key = (relation.subject.node_id, relation.type, relation.object.node_id)
            if key not in edge_data:
                edge_data[key] = {
                    "type": relation.type,
                    "weight": 0,
                    "sources": [],
                }
            if chunk_id not in edge_data[key]["sources"]:
                edge_data[key]["sources"].append(chunk_id)
                edge_data[key]["weight"] += 1

    # Добавляем рёбра в граф
    for (subj_id, _rel_type, obj_id), data in edge_data.items():
        graph.add_edge(subj_id, obj_id, **data)

    # Разбор встречных REPLACED_BY 
    conflicts = 0
    to_remove: list[tuple[str, str]] = []

    for u, v, data in list(graph.edges(data=True)):
        if data.get("type") != "REPLACED_BY":
            continue
        if (u, v) in to_remove:
            continue
        if graph.has_edge(v, u):
            reverse = graph.edges[v, u]
            if reverse.get("type") != "REPLACED_BY":
                continue
            conflicts += 1
            w_forward = data["weight"]
            w_backward = reverse["weight"]
            if w_forward > w_backward:
                to_remove.append((v, u))
            elif w_backward > w_forward:
                to_remove.append((u, v))
            else:
                to_remove.append((u, v))
                to_remove.append((v, u))

    for u, v in to_remove:
        if graph.has_edge(u, v):
            graph.remove_edge(u, v)

    graph.graph["conflicts"] = conflicts
    return graph
