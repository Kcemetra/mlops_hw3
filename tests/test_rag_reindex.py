from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from nimbus.agent.embeddings import get_embedder
from nimbus.agent.retrieval import search_knowledge_chunks
from nimbus.config import get_settings
from nimbus.seed import seed_domain, seed_knowledge
from nimbus.storage.db import create_sync_pool, resolve_path
from tests.conftest import auth_headers, parse_sse


def test_only_public_current_indexed(app_client):
    pool = create_sync_pool()
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT kc.document_id, kc.version, kc.scope
                FROM knowledge_chunks kc
                JOIN knowledge_generations kg ON kg.generation_id = kc.generation_id
                WHERE kg.is_active = TRUE
                """
            )
            rows = cur.fetchall()
    pool.close()

    doc_versions = {(r["document_id"], r["version"]) for r in rows}
    assert all(r["scope"] == "public" for r in rows)
    assert ("aurora_rules", 1) not in doc_versions
    assert ("borealis_rules", 1) not in doc_versions
    assert ("aurora_operator_note", 1) not in doc_versions
    assert ("upload_limits", 1) not in doc_versions  
    assert ("upload_limits", 2) in doc_versions


def test_reindex_removes_old_version(app_client, tmp_path: Path):
    settings = get_settings()
    orig_path = resolve_path(settings.hydra_cfg.data.knowledge_path)
    docs = [json.loads(line) for line in orig_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    updated = []
    for d in docs:
        if d["document_id"] == "upload_limits" and d["version"] == 2:
            d = dict(d, status="obsolete")
        updated.append(d)
    updated.append(
        {
            "document_id": "upload_limits",
            "version": 3,
            "title": "Размер загружаемого файла",
            "text": "Максимальный размер одного файла: Starter — 200 МиБ, Team — 2048 МиБ, Business — 20480 МиБ.",
            "scope": "public",
            "tenant_id": None,
            "status": "current",
            "source_kind": "manual",
        }
    )
    tmp_kb = tmp_path / "knowledge_v3.jsonl"
    tmp_kb.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in updated), encoding="utf-8")

    pool = create_sync_pool()
    embedder = get_embedder("mock")
    try:
        with pool.connection() as conn:
            res = seed_knowledge(conn, tmp_kb, embedder)
            assert res["skipped"] is False
            found = search_knowledge_chunks(
                conn,
                embedder,
                "Максимальный размер загружаемого файла на тарифе Team МиБ",
                fetch_k=10,
                top_k=4,
                rerank_lexical_weight=0.35,
            )
            versions = {(c["document_id"], c["version"]) for c in found["chunks"]}
            assert ("upload_limits", 3) in versions
            assert ("upload_limits", 2) not in versions

            res2 = seed_knowledge(conn, tmp_kb, embedder)
            assert res2["skipped"] is True
        with pool.connection() as conn:
            seed_knowledge(conn, orig_path, embedder, force=True)
    finally:
        pool.close()


@pytest.mark.asyncio
async def test_reseed_preserves_created_tickets(app_client: httpx.AsyncClient):
    settings = get_settings()
    r = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("alice"),
        json={"dialog_id": "d-reseed", "message": "Подготовь обращение: медленная загрузка."},
    )
    assert r.status_code == 200
    events = parse_sse(r.text)
    prop = next(d for ev, d in events if ev == "proposal")

    c = await app_client.post(
        f"/v1/proposals/{prop['proposal_id']}/confirm",
        headers={**auth_headers("alice"), "Idempotency-Key": "reseed-confirm-1"},
    )
    assert c.status_code == 200
    ticket_id = c.json()["ticket_id"]
    pool = create_sync_pool()
    with pool.connection() as conn:
        seed_domain(conn, resolve_path(settings.hydra_cfg.data.service_state_path), reset_tickets=False)
    pool.close()

    async with httpx.AsyncClient(timeout=10.0) as dom:
        t_resp = await dom.get(
            f"{settings.domain_api_url}/v1/tickets/{ticket_id}",
            headers={"X-Auth-User-Id": "alice", "X-Auth-Tenant-Id": "aurora", "X-Auth-Role": "user"},
        )
        assert t_resp.status_code == 200
        assert t_resp.json()["ticket_id"] == ticket_id
