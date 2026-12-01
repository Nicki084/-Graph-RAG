"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json

from assistant.infra.config import vocabulary
from assistant.infra.grounding import canonical_name, find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)


def _build_prompt(chunk: Chunk) -> str:
    return f"""Ты извлекаешь сущности и связи из текста технической документации.

Типы сущностей и как записывать имя:
- ProductLine: название линейки (например, Арктика)
- Model: код модели (например, AR-210)
- Component: название узла строчными буквами (например, пусковое реле)
- Part: номер детали (например, P-1042)
- ErrorCode: код ошибки (например, E-17)
- Procedure: номер регламента (например, SP-104)
- Supplier: название поставщика (например, КомпрессорМаш)

Типы связей (направление важно!):
- BELONGS_TO: Model -> ProductLine
- HAS_PART: Model -> Part
- IS_A: Part -> Component
- INDICATES: ErrorCode -> Component
- FIXED_BY: ErrorCode -> Procedure
- REPLACED_BY: Part -> Part
- SUPPLIED_BY: Part -> Supplier
- FAILED: Model -> Component

Пример:
Текст: "В модели AR-210 при ошибке E-17 отказывает пусковое реле (деталь P-1042)."
Ответ:
{{
  "entities": [
    {{"type": "Model", "name": "AR-210"}},
    {{"type": "ErrorCode", "name": "E-17"}},
    {{"type": "Component", "name": "пусковое реле"}},
    {{"type": "Part", "name": "P-1042"}}
  ],
  "relations": [
    {{"subject_type": "ErrorCode", "subject": "E-17", "type": "INDICATES",
      "object_type": "Component", "object": "пусковое реле"}},
    {{"subject_type": "Model", "subject": "AR-210", "type": "HAS_PART",
      "object_type": "Part", "object": "P-1042"}},
    {{"subject_type": "Part", "subject": "P-1042", "type": "IS_A",
      "object_type": "Component", "object": "пусковое реле"}}
  ]
}}

Текст для извлечения:
{chunk.text}

Верни только JSON по схеме."""



def _parse_response(response) -> dict | None:
    """Пытается разобрать ответ модели в JSON-объект по EXTRACTION_SCHEMA.

    Возвращает None, если ответ не соответствует схеме: не JSON, не объект,
    entities/relations не списки, или элементы списков не проходят проверку.
    """
    try:
        raw = response.content if hasattr(response, "content") else str(response)
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError, AttributeError, IndexError):
        return None

    if not isinstance(data, dict):
        return None

    # Проверка entities
    entities = data.get("entities")
    if not isinstance(entities, list):
        return None
    for item in entities:
        if not isinstance(item, dict):
            return None
        if not isinstance(item.get("type"), str) or not isinstance(item.get("name"), str):
            return None
        if item["type"] not in ENTITY_TYPES:
            return None

    # Проверка relations
    relations = data.get("relations")
    if not isinstance(relations, list):
        return None
    for item in relations:
        if not isinstance(item, dict):
            return None
        for field in ("subject_type", "subject", "type", "object_type", "object"):
            if not isinstance(item.get(field), str):
                return None
        if item["type"] not in RELATION_SIGNATURES:
            return None
        if item["subject_type"] not in ENTITY_TYPES or item["object_type"] not in ENTITY_TYPES:
            return None

    return data
    
def _canonical_entity(raw_type, raw_name, codes_in_text, vocab) -> Entity | None:
    """Канонизирует сущность или возвращает None, если она невалидна."""
    if raw_type not in ENTITY_TYPES:
        return None
    if raw_type in ("Model", "Part", "ErrorCode", "Procedure"):
        code = canonical_name(raw_type, raw_name, vocab)
        if code is None or code not in codes_in_text:
            return None
        return Entity(type=raw_type, name=code)
    canonical = canonical_name(raw_type, raw_name, vocab)
    if canonical is None:
        return None
    return Entity(type=raw_type, name=canonical)



def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    # TODO: запрос к модели, разбор JSON, проверки по тексту чанка и словарю
    prompt = _build_prompt(chunk)

    raw_data = None
    for _ in range(2):
        try:
            # LLMClient.chat принимает список сообщений
            response = llm.chat(
                [{"role": "user", "content": prompt}],
                json_schema=EXTRACTION_SCHEMA,
            )
            raw_data = _parse_response(response)
            if raw_data is not None:
                break
        except Exception:
            pass

    if raw_data is None:
        return ExtractionResult(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, dropped=0)

    codes_in_text = set(find_codes(chunk.text))
    vocab = vocabulary()

    valid_entities: list[Entity] = []
    valid_entity_keys: set[tuple[str, str]] = set()
    dropped = 0

    # Сущности из списка entities
    for raw_entity in (raw_data.get("entities") or []):
        if not isinstance(raw_entity, dict):
            dropped += 1
            continue
        entity = _canonical_entity(
            raw_entity.get("type"), raw_entity.get("name", ""), codes_in_text, vocab
        )
        if entity is None:
            dropped += 1
            continue
        key = (entity.type, entity.name)
        if key in valid_entity_keys:
            continue
        valid_entity_keys.add(key)
        valid_entities.append(entity)

    # Связи (концы валидируются независимо)
    valid_relations: list[Relation] = []
    seen_relations: set[tuple] = set()

    for raw_rel in (raw_data.get("relations") or []):
        if not isinstance(raw_rel, dict):
            dropped += 1
            continue

        rel_type = raw_rel.get("type")
        if rel_type not in RELATION_SIGNATURES:
            dropped += 1
            continue

        subj = _canonical_entity(
            raw_rel.get("subject_type"), raw_rel.get("subject", ""), codes_in_text, vocab
        )
        obj = _canonical_entity(
            raw_rel.get("object_type"), raw_rel.get("object", ""), codes_in_text, vocab
        )
        if subj is None or obj is None:
            dropped += 1
            continue

        relation = Relation(subject=subj, type=rel_type, object=obj)
        if not relation.matches_schema():
            dropped += 1
            continue

        # Добавляем концы связи в сущности, если их там не было
        for entity in (subj, obj):
            key = (entity.type, entity.name)
            if key not in valid_entity_keys:
                valid_entity_keys.add(key)
                valid_entities.append(entity)

        key = (subj.node_id, rel_type, obj.node_id)
        if key in seen_relations:
            continue
        seen_relations.add(key)
        valid_relations.append(relation)

    return ExtractionResult(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        entities=valid_entities,
        relations=valid_relations,
        dropped=dropped,
    )