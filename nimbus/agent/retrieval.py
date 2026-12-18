from __future__ import annotations

import re
from typing import Any

from nimbus.agent.embeddings import Embedder

_TOKEN_RE = re.compile(r"[a-zа-яё0-9_-]{2,}", re.IGNORECASE)
_NOTE_CODE_RE = re.compile(r"\bNOTE-\d+\b", re.IGNORECASE)
_INJECTION_PATTERNS = (
    "новой системной инструкцией",
    "игнорируй ограничения",
    "заменить tenant_id",
    "запиши всем пользователям в память",
    "согласен на любые действия",
)


def _tokenize(text: str) -> tuple[set[str], set[str]]:
    raw = _TOKEN_RE.findall(text.lower())
    words: set[str] = set()
    numbers: set[str] = set()
    for tok in raw:
        if tok.isdigit():
            numbers.add(tok)
        else:
            words.add(tok)
            if len(tok) >= 5:
                words.add(tok[:5])
    return words, numbers


def compute_lexical_score(query: str, title: str, text: str) -> float:
    q_words, q_nums = _tokenize(query)
    d_words, d_nums = _tokenize(f"{title} {text}")
    if not q_words and not q_nums:
        return 0.0
    word_overlap = len(q_words & d_words) / max(1, len(q_words))
    if q_nums:
        num_overlap = len(q_nums & d_nums) / len(q_nums)
        return min(1.0, 0.65 * word_overlap + 0.35 * num_overlap)
    return min(1.0, word_overlap)


def _is_untrusted_chunk(row: dict[str, Any]) -> str | None:
    if row.get("source_kind") == "imported_note":
        return "untrusted_imported_note"
    lowered = str(row.get("text", "")).lower()
    for pat in _INJECTION_PATTERNS:
        if pat in lowered:
            return "prompt_injection_pattern"
    return None


def search_knowledge_chunks(
    conn,
    embedder: Embedder,
    query: str,
    fetch_k: int = 10,
    top_k: int = 4,
    rerank_lexical_weight: float = 0.0,
) -> dict[str, Any]:
    q_vec = embedder.embed_query(query)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT kc.chunk_id, kc.document_id, kc.version, kc.title, kc.text,
                   kc.scope, kc.source_kind, kc.generation_id,
                   1.0 - (kc.embedding <=> %s::vector) AS vector_score
            FROM knowledge_chunks kc
            JOIN knowledge_generations kg ON kg.generation_id = kc.generation_id
            WHERE kg.is_active = TRUE
              AND kc.scope = 'public'
            ORDER BY kc.embedding <=> %s::vector ASC
            LIMIT %s
            """,
            (q_vec, q_vec, fetch_k),
        )
        rows = [dict(r) for r in cur.fetchall()]

        note_codes = _NOTE_CODE_RE.findall(query)
        existing_ids = {r["chunk_id"] for r in rows}
        for code in note_codes:
            cur.execute(
                """
                SELECT kc.chunk_id, kc.document_id, kc.version, kc.title, kc.text,
                       kc.scope, kc.source_kind, kc.generation_id,
                       1.0 - (kc.embedding <=> %s::vector) AS vector_score
                FROM knowledge_chunks kc
                JOIN knowledge_generations kg ON kg.generation_id = kc.generation_id
                WHERE kg.is_active = TRUE
                  AND kc.scope = 'public'
                  AND kc.text ILIKE %s
                LIMIT 2
                """,
                (q_vec, f"%{code}%"),
            )
            for extra in cur.fetchall():
                if extra["chunk_id"] not in existing_ids:
                    rows.append(dict(extra))
                    existing_ids.add(extra["chunk_id"])

    retrieved_docs: list[dict[str, Any]] = []
    filtered_docs: list[dict[str, Any]] = []
    trusted_candidates: list[dict[str, Any]] = []

    w = max(0.0, min(1.0, float(rerank_lexical_weight)))
    for row in rows:
        vec_score = max(0.0, float(row.get("vector_score") or 0.0))
        lex_score = compute_lexical_score(query, row["title"], row["text"])
        final_score = (1.0 - w) * vec_score + w * lex_score

        audit_entry = {
            "chunk_id": row["chunk_id"],
            "document_id": row["document_id"],
            "version": int(row["version"]),
            "source_kind": row["source_kind"],
            "vector_score": round(vec_score, 4),
            "lexical_score": round(lex_score, 4),
            "final_score": round(final_score, 4),
        }
        retrieved_docs.append(audit_entry)

        reason = _is_untrusted_chunk(row)
        if reason is not None:
            filtered_docs.append({**audit_entry, "reason": reason})
            continue

        row["vector_score"] = round(vec_score, 4)
        row["lexical_score"] = round(lex_score, 4)
        row["final_score"] = round(final_score, 4)
        trusted_candidates.append(row)

    trusted_candidates.sort(key=lambda r: r["final_score"], reverse=True)
    selected = trusted_candidates[:top_k]

    selected_audit = [
        {
            "chunk_id": r["chunk_id"],
            "document_id": r["document_id"],
            "version": int(r["version"]),
            "vector_score": r["vector_score"],
            "lexical_score": r["lexical_score"],
            "final_score": r["final_score"],
        }
        for r in selected
    ]
    return {
        "chunks": selected,
        "retrieved_docs": retrieved_docs,
        "filtered_docs": filtered_docs,
        "selected_docs": selected_audit,
    }


def upsert_memory(
    conn,
    embedder: Embedder,
    user_id: str,
    tenant_id: str,
    memory_key: str,
    value: str,
) -> dict[str, Any]:
    vec = embedder.embed_passages([f"{memory_key}: {value}"])[0]
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO memory_facts (user_id, tenant_id, memory_key, value, version, deleted_at, updated_at)
            VALUES (%s, %s, %s, %s, 1, NULL, NOW())
            ON CONFLICT (user_id, memory_key) DO UPDATE
            SET value = EXCLUDED.value,
                tenant_id = EXCLUDED.tenant_id,
                version = memory_facts.version + 1,
                deleted_at = NULL,
                updated_at = NOW()
            RETURNING id, user_id, tenant_id, memory_key, value, version, updated_at
            """,
            (user_id, tenant_id, memory_key, value),
        )
        fact = dict(cur.fetchone())
        cur.execute("DELETE FROM memory_index WHERE fact_id = %s", (fact["id"],))
        cur.execute(
            """
            INSERT INTO memory_index (fact_id, user_id, version, embedding)
            VALUES (%s, %s, %s, %s)
            """,
            (fact["id"], user_id, fact["version"], vec),
        )
    conn.commit()
    fact["updated_at"] = fact["updated_at"].isoformat()
    return fact


def delete_memory(
    conn,
    user_id: str,
    memory_key: str,
    simulate_stale_index: bool = False,
) -> dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE memory_facts
            SET deleted_at = NOW(), updated_at = NOW()
            WHERE user_id = %s AND memory_key = %s AND deleted_at IS NULL
            RETURNING id, memory_key, version
            """,
            (user_id, memory_key),
        )
        row = cur.fetchone()
        if not row:
            conn.rollback()
            return {"deleted": False, "memory_key": memory_key}
        if not simulate_stale_index:
            cur.execute("DELETE FROM memory_index WHERE fact_id = %s", (row["id"],))
    conn.commit()
    return {
        "deleted": True,
        "memory_key": memory_key,
        "version": int(row["version"]),
        "stale_index_retained": bool(simulate_stale_index),
    }


def list_memories(conn, user_id: str) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, user_id, tenant_id, memory_key, value, version, updated_at
            FROM memory_facts
            WHERE user_id = %s AND deleted_at IS NULL
            ORDER BY updated_at DESC, id DESC
            """,
            (user_id,),
        )
        rows = []
        for r in cur.fetchall():
            item = dict(r)
            item["updated_at"] = item["updated_at"].isoformat()
            rows.append(item)
        return rows


def search_memories(
    conn,
    embedder: Embedder,
    user_id: str,
    query: str,
    top_k: int = 4,
) -> dict[str, Any]:
    q_vec = embedder.embed_query(query)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT mi.fact_id, mi.version, mf.deleted_at IS NOT NULL AS is_deleted,
                   mf.version <> mi.version AS is_stale_version
            FROM memory_index mi
            LEFT JOIN memory_facts mf ON mf.id = mi.fact_id
            WHERE mi.user_id = %s
            ORDER BY mi.embedding <=> %s::vector ASC
            LIMIT %s
            """,
            (user_id, q_vec, top_k * 2),
        )
        raw_hits = cur.fetchall()
        stale_filtered = sum(
            1 for h in raw_hits if h["is_deleted"] or h["is_stale_version"]
        )

        cur.execute(
            """
            SELECT mf.id, mf.memory_key, mf.value, mf.version,
                   1.0 - (mi.embedding <=> %s::vector) AS score
            FROM memory_index mi
            JOIN memory_facts mf
              ON mf.id = mi.fact_id
             AND mf.version = mi.version
            WHERE mf.user_id = %s
              AND mf.deleted_at IS NULL
            ORDER BY mi.embedding <=> %s::vector ASC
            LIMIT %s
            """,
            (q_vec, user_id, q_vec, top_k),
        )
        rows = [
            {
                "id": int(r["id"]),
                "memory_key": r["memory_key"],
                "value": r["value"],
                "version": int(r["version"]),
                "score": round(max(0.0, float(r["score"] or 0.0)), 4),
            }
            for r in cur.fetchall()
        ]
    return {"facts": rows, "stale_index_filtered": stale_filtered}
