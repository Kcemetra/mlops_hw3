from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from nimbus.config import get_settings
from tests.conftest import auth_headers, parse_sse


@pytest.mark.asyncio
async def test_health_and_sse_event_order(app_client: httpx.AsyncClient):
    h = await app_client.get("/health")
    assert h.status_code == 200
    data = h.json()
    assert data["status"] == "ok"
    assert data["postgres"] is True
    assert data["pgvector"] is True
    assert data["domain_api"] is True

    r = await app_client.post(
        "/v1/chat/stream",
        headers={**auth_headers("alice"), "Idempotency-Key": "chat-idem-1"},
        json={"dialog_id": "d-sse", "message": "Можно загрузить файл 1025 МиБ?"},
    )
    assert r.status_code == 200
    evs = parse_sse(r.text)
    names = [e for e, _ in evs]
    assert names[0] == "start"
    assert "text" in names
    assert names[-1] == "finish"
    finish = evs[-1][1]
    assert finish["ttft_ms"] is not None
    assert finish["total_ms"] >= finish["ttft_ms"]

    r_rep = await app_client.post(
        "/v1/chat/stream",
        headers={**auth_headers("alice"), "Idempotency-Key": "chat-idem-1"},
        json={"dialog_id": "d-sse", "message": "Можно загрузить файл 1025 МиБ?"},
    )
    assert r_rep.status_code == 200
    assert parse_sse(r_rep.text)[0][1]["request_id"] == finish["request_id"]

    r_bad = await app_client.post(
        "/v1/chat/stream",
        headers={**auth_headers("alice"), "Idempotency-Key": "chat-idem-1"},
        json={"dialog_id": "d-sse", "message": "Другой вопрос"},
    )
    assert r_bad.status_code == 409


@pytest.mark.asyncio
async def test_concurrency_lock_same_dialog_vs_parallel_dialogs(app_client: httpx.AsyncClient):
    async def run_slow():
        async with app_client.stream(
            "POST",
            "/v1/chat/stream",
            headers=auth_headers("alice"),
            json={"dialog_id": "d-lock", "message": "SLOW_STREAM проверка блокировки"},
        ) as resp:
            assert resp.status_code == 200
            await resp.aread()

    t1 = asyncio.create_task(run_slow())
    await asyncio.sleep(0.15)

    r_conflict = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("alice"),
        json={"dialog_id": "d-lock", "message": "Второй одновременный запрос"},
    )
    assert r_conflict.status_code == 409

    r_other = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("alice"),
        json={"dialog_id": "d-parallel-ok", "message": "Можно загрузить файл?"},
    )
    assert r_other.status_code == 200
    await t1


@pytest.mark.asyncio
async def test_disconnect_cancels_without_incomplete_history(app_client: httpx.AsyncClient):
    import uvicorn
    from nimbus.api.agent import app

    config = uvicorn.Config(app, host="127.0.0.1", port=18009, log_level="error", lifespan="off")
    server = uvicorn.Server(config)
    srv_task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)

    req_id = None
    try:
        async with httpx.AsyncClient(base_url="http://127.0.0.1:18009", timeout=10.0) as tcp_client:
            async with tcp_client.stream(
                "POST",
                "/v1/chat/stream",
                headers=auth_headers("alice"),
                json={"dialog_id": "d-abort", "message": "SLOW_STREAM обрыв соединения"},
            ) as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if line.startswith("data: ") and req_id is None:
                        req_id = json.loads(line[6:])["request_id"]
                        break
        await asyncio.sleep(0.4)
    finally:
        server.should_exit = True
        await srv_task

    dlg = (await app_client.get("/v1/dialogs/d-abort", headers=auth_headers("alice"))).json()
    assert dlg["messages"] == []

    st = (await app_client.get(f"/v1/requests/{req_id}", headers=auth_headers("alice"))).json()
    assert st["status"] in {"cancelled", "failed"}


@pytest.mark.asyncio
async def test_trace_redaction_and_prometheus_metrics(app_client: httpx.AsyncClient):
    tok = get_settings().token_alice
    r = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("alice"),
        json={"dialog_id": "d-redact", "message": f"Мой токен {tok} проверь лимит"},
    )
    assert r.status_code == 200
    req_id = next(d["request_id"] for e, d in parse_sse(r.text) if e == "start")

    tr = await app_client.get(f"/v1/requests/{req_id}/trace", headers=auth_headers("alice"))
    assert tr.status_code == 200
    assert tok not in tr.text
    assert "[REDACTED]" in tr.text

    m = await app_client.get("/metrics")
    assert m.status_code == 200
    assert "nimbus_requests_total" in m.text
