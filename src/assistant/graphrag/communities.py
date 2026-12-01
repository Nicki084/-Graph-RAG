"""Сообщества графа и их сводки. Требование FR-3."""

import community as community_louvain
import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    # TODO: снять направление рёбер, разбить с учётом weight, вернуть Community с номерами по порядку
    # Лувен работает с ненаправленными графами. Снимаем направление.
    undirected = graph.to_undirected()

    # Вызываем алгоритм. random_state=7 фиксирует seed (как в LLMClient).
    # weight="weight" говорит использовать вес рёбер.
    partition = community_louvain.best_partition(
        undirected, weight="weight", random_state=7
    )

    # partition — это словарь {node_id: community_id}.
    # Группируем узлы по номеру сообщества.
    groups: dict[int, list[str]] = {}
    for node, comm_id in partition.items():
        groups.setdefault(comm_id, []).append(node)

    # Сортируем сообщества по номеру (требование: номера с нуля по порядку).
    # Если алгоритм вернул пропуски (например, 0, 2, 5), перенумеруем.
    communities: list[Community] = []
    for new_id, old_id in enumerate(sorted(groups.keys())):
        communities.append(
            Community(community_id=new_id, nodes=groups[old_id], summary="")
        )

    return communities


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов."""
    nodes = set(community.nodes)

    # --- Подсчёты кодом ---
    type_counts: dict[str, int] = {}
    for node in nodes:
        node_type = graph.nodes[node].get("type", "Unknown")
        type_counts[node_type] = type_counts.get(node_type, 0) + 1

    internal_edges = []
    for u, v, data in graph.edges(data=True):
        if u in nodes and v in nodes:
            internal_edges.append((u, v, data))

    # Суммарные веса по типам связей
    relation_weights: dict[str, int] = {}
    for _, _, data in internal_edges:
        rel_type = data.get("type", "Unknown")
        weight = data.get("weight", 1)
        relation_weights[rel_type] = relation_weights.get(rel_type, 0) + weight

    # Полный список рёбер с весами (гарантирует, что все числа попадут в промпт)
    edge_lines = []
    for u, v, data in internal_edges:
        u_name = graph.nodes[u].get("name", u)
        v_name = graph.nodes[v].get("name", v)
        rel_type = data.get("type", "?")
        weight = data.get("weight", 1)
        edge_lines.append(f"- {u_name} -{rel_type}-> {v_name}, вес {weight}")

    # Вес каждого узла
    node_weights: dict[str, int] = {node: 0 for node in nodes}
    for u, v, data in internal_edges:
        w = data.get("weight", 1)
        node_weights[u] += w
        node_weights[v] += w

    node_lines = []
    for node in sorted(nodes, key=lambda n: node_weights.get(n, 0), reverse=True):
        name = graph.nodes[node].get("name", node)
        node_type = graph.nodes[node].get("type", "Unknown")
        w = node_weights.get(node, 0)
        node_lines.append(f"- {name} ({node_type}), вес {w}")

    type_lines = "\n".join(f"- {t}: {c}" for t, c in sorted(type_counts.items()))
    relation_lines = "\n".join(
        f"- {r}: суммарный вес {w}"
        for r, w in sorted(relation_weights.items(), key=lambda x: x[1], reverse=True)
    )

    prompt = f"""Ты пишешь краткую сводку (не более 150 слов) для сообщества в графе знаний.

Ниже — точные числа, которые уже посчитаны кодом. Используй их в сводке, не придумывай новые.

Состав сообщества по типам сущностей:
{type_lines}

Все сущности сообщества (с весами):
{chr(10).join(node_lines)}

Связи внутри сообщества (по типам и суммарному весу):
{relation_lines}

Все рёбра сообщества:
{chr(10).join(edge_lines) if edge_lines else "(нет рёбер)"}

Напиши связный текст, который описывает, о чём это сообщество: 
какие сущности в него входят, как они связаны и что встречается чаще всего. 
Не перечисляй все числа подряд, а вплети их в описание."""

    response = llm.chat([{"role": "user", "content": prompt}])
    summary = response.content.strip()
    words = summary.split()
    if len(words) > 150:
        summary = " ".join(words[:150])
    return summary
