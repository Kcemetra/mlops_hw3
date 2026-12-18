from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from nimbus.agent.embeddings import Embedder, get_embedder
from nimbus.config import get_settings
from nimbus.storage.db import create_sync_pool, init_schema_sync, resolve_path


def chunk_text(text: str, size: int = 650, overlap: int = 100) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= size:
        return [cleaned]
    chunks: list[str] = []
    step = max(1, size - overlap)
    for start in range(0, len(cleaned), step):
        chunks.append(cleaned[start : start + size])
        if start + size >= len(cleaned):
            break
    return chunks


def seed_domain(conn, state_path: Path, reset_tickets: bool = False) -> dict[str, int]:
    state = json.loads(state_path.read_text(encoding="utf-8"))
    with conn.cursor() as cur:
        if reset_tickets:
            cur.execute("DELETE FROM domain.idempotency_keys")
            cur.execute("DELETE FROM domain.tickets")

        for item in state["identities"]:
            cur.execute(
                """
                INSERT INTO domain.identities (user_id, tenant_id, role)
                VALUES (%s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE
                SET tenant_id = EXCLUDED.tenant_id, role = EXCLUDED.role
                """,
                (item["user_id"], item["tenant_id"], item["role"]),
            )

        for acc in state["accounts"]:
            cur.execute(
                """
                INSERT INTO domain.accounts (tenant_id, name, plan, region, storage_used_gib, storage_limit_gib)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id) DO UPDATE
                SET name = EXCLUDED.name,
                    plan = EXCLUDED.plan,
                    region = EXCLUDED.region,
                    storage_used_gib = EXCLUDED.storage_used_gib,
                    storage_limit_gib = EXCLUDED.storage_limit_gib
                """,
                (
                    acc["tenant_id"],
                    acc["name"],
                    acc["plan"],
                    acc["region"],
                    acc["storage_used_gib"],
                    acc["storage_limit_gib"],
                ),
            )

        for st in state["service_statuses"]:
            cur.execute(
                """
                INSERT INTO domain.service_statuses (service_id, region, status, incident_id, description)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (service_id, region) DO UPDATE
                SET status = EXCLUDED.status,
                    incident_id = EXCLUDED.incident_id,
                    description = EXCLUDED.description
                """,
                (st["service_id"], st["region"], st["status"], st["incident_id"], st["description"]),
            )

        for t in state["tickets"]:
            cur.execute(
                """
                INSERT INTO domain.tickets (ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, is_seed)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, TRUE)
                ON CONFLICT (ticket_id) DO NOTHING
                """,
                (
                    t["ticket_id"],
                    t["user_id"],
                    t["tenant_id"],
                    t["service_id"],
                    t["subject"],
                    t["description"],
                    t["priority"],
                    t["status"],
                ),
            )
    conn.commit()
    return {
        "identities": len(state["identities"]),
        "accounts": len(state["accounts"]),
        "service_statuses": len(state["service_statuses"]),
        "seed_tickets": len(state["tickets"]),
    }


def seed_knowledge(
    conn,
    knowledge_path: Path,
    embedder: Embedder,
    chunk_size: int = 650,
    chunk_overlap: int = 100,
    force: bool = False,
) -> dict[str, int | str | bool]:
    """Index only current public documents and switch active generation transactionally."""
    raw_lines = [
        json.loads(line)
        for line in knowledge_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eligible = [
        d for d in raw_lines if d.get("scope") == "public" and d.get("status") == "current"
    ]
    eligible.sort(key=lambda d: (d["document_id"], d["version"]))

    corpus_payload = json.dumps(
        {
            "docs": eligible,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "embedder": type(embedder).__name__,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    corpus_hash = hashlib.sha256(corpus_payload.encode("utf-8")).hexdigest()[:16]

    with conn.cursor() as cur:
        cur.execute(
            "SELECT generation_id, corpus_hash FROM knowledge_generations WHERE is_active = TRUE LIMIT 1"
        )
        active = cur.fetchone()
        if active and active["corpus_hash"] == corpus_hash and not force:
            cur.execute(
                "SELECT COUNT(*) AS cnt FROM knowledge_chunks WHERE generation_id = %s",
                (active["generation_id"],),
            )
            cnt = cur.fetchone()["cnt"]
            return {
                "skipped": True,
                "generation_id": active["generation_id"],
                "corpus_hash": corpus_hash,
                "documents": len(eligible),
                "chunks": cnt,
            }

    records: list[dict] = []
    for doc in eligible:
        full_text = f"{doc['title']}\n{doc['text']}"
        parts = chunk_text(full_text, size=chunk_size, overlap=chunk_overlap)
        for idx, part in enumerate(parts):
            records.append(
                {
                    "document_id": doc["document_id"],
                    "version": int(doc["version"]),
                    "title": doc["title"],
                    "text": part,
                    "scope": doc["scope"],
                    "source_kind": doc.get("source_kind", "manual"),
                    "idx": idx,
                }
            )

    vectors = embedder.embed_passages([r["text"] for r in records])

    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO knowledge_generations (corpus_hash, is_active) VALUES (%s, FALSE) RETURNING generation_id",
            (corpus_hash,),
        )
        gen_id = cur.fetchone()["generation_id"]
        for rec, vec in zip(records, vectors, strict=True):
            chunk_id = f"g{gen_id}:{rec['document_id']}@v{rec['version']}#c{rec['idx']}"
            cur.execute(
                """
                INSERT INTO knowledge_chunks
                    (chunk_id, generation_id, document_id, version, title, text, scope, source_kind, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    chunk_id,
                    gen_id,
                    rec["document_id"],
                    rec["version"],
                    rec["title"],
                    rec["text"],
                    rec["scope"],
                    rec["source_kind"],
                    vec,
                ),
            )
        cur.execute("UPDATE knowledge_generations SET is_active = FALSE WHERE is_active = TRUE")
        cur.execute(
            "UPDATE knowledge_generations SET is_active = TRUE WHERE generation_id = %s",
            (gen_id,),
        )
    conn.commit()
    return {
        "skipped": False,
        "generation_id": gen_id,
        "corpus_hash": corpus_hash,
        "documents": len(eligible),
        "chunks": len(records),
    }


def rebuild_memory_index(conn, embedder: Embedder) -> dict[str, int]:
    """Synchronize memory_index vectors against active memory_facts."""
    with conn.cursor() as cur:
        cur.execute(
            """
            DELETE FROM memory_index mi
            WHERE NOT EXISTS (
                SELECT 1 FROM memory_facts mf
                WHERE mf.id = mi.fact_id
                  AND mf.version = mi.version
                  AND mf.deleted_at IS NULL
            )
            """
        )
        removed = cur.rowcount
        cur.execute(
            """
            SELECT mf.id, mf.user_id, mf.memory_key, mf.value, mf.version
            FROM memory_facts mf
            WHERE mf.deleted_at IS NULL
              AND NOT EXISTS (
                  SELECT 1 FROM memory_index mi
                  WHERE mi.fact_id = mf.id AND mi.version = mf.version
              )
            """
        )
        missing = cur.fetchall()
        if missing:
            texts = [f"{r['memory_key']}: {r['value']}" for r in missing]
            vecs = embedder.embed_passages(texts)
            for row, vec in zip(missing, vecs, strict=True):
                cur.execute(
                    """
                    INSERT INTO memory_index (fact_id, user_id, version, embedding)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (row["id"], row["user_id"], row["version"], vec),
                )
    conn.commit()
    return {"removed_stale": removed, "reindexed": len(missing)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed NimbusDesk domain state and vector knowledge base.")
    parser.add_argument("--knowledge-path", default=None, help="Override path to knowledge.jsonl")
    parser.add_argument("--state-path", default=None, help="Override path to service_state.json")
    parser.add_argument("--rebuild-memory", action="store_true", help="Only rebuild memory_index vectors")
    parser.add_argument("--force", action="store_true", help="Force new knowledge generation even if hash matches")
    args = parser.parse_args()

    settings = get_settings()
    embedder = get_embedder()
    pool = create_sync_pool()
    with pool.connection() as conn:
        init_schema_sync(conn)
        if args.rebuild_memory:
            res = rebuild_memory_index(conn, embedder)
            print(json.dumps({"memory_rebuild": res}, ensure_ascii=False))
        else:
            s_path = resolve_path(args.state_path or settings.hydra_cfg.data.service_state_path)
            k_path = resolve_path(args.knowledge_path or settings.hydra_cfg.data.knowledge_path)
            dom_res = seed_domain(conn, s_path, reset_tickets=False)
            kn_res = seed_knowledge(
                conn,
                k_path,
                embedder,
                chunk_size=int(settings.hydra_cfg.retrieval.chunk_size),
                chunk_overlap=int(settings.hydra_cfg.retrieval.chunk_overlap),
                force=args.force,
            )
            print(json.dumps({"domain": dom_res, "knowledge": kn_res}, ensure_ascii=False))
    pool.close()


if __name__ == "__main__":
    main()
