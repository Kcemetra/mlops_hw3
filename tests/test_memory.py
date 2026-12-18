from __future__ import annotations

import httpx
import pytest

from nimbus.config import get_settings
from tests.conftest import auth_headers, parse_sse


@pytest.mark.asyncio
async def test_memory_cross_dialog_and_update(app_client: httpx.AsyncClient):
    r1 = await app_client.post(
        "/v1/memory",
        headers=auth_headers("alice"),
        json={"memory_key": "client_os", "value": "Linux"},
    )
    assert r1.status_code == 200

    r2 = await app_client.put(
        "/v1/memory/client_os",
        headers=auth_headers("alice"),
        json={"value": "Windows"},
    )
    assert r2.status_code == 200
    assert r2.json()["fact"]["version"] == 2

    chat = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("alice"),
        json={"dialog_id": "d-mem-fresh", "message": "Для какой ОС я просил инструкции?"},
    )
    assert chat.status_code == 200
    text = "".join(d["delta"] for e, d in parse_sse(chat.text) if e == "text")
    assert "Windows" in text
    assert "Linux" not in text


@pytest.mark.asyncio
async def test_deleted_memory_never_leaks_even_with_stale_vector_index(app_client: httpx.AsyncClient):
    settings = get_settings()
    await app_client.post(
        "/v1/memory",
        headers=auth_headers("alice"),
        json={"memory_key": "private_note", "value": "PRIVATE-MEMORY-593"},
    )

    d = await app_client.delete(
        "/v1/memory/private_note?simulate_stale_index=true",
        headers={**auth_headers("alice"), "X-Admin-Token": settings.internal_admin_token},
    )
    assert d.status_code == 200
    assert d.json()["stale_index_retained"] is True

    chat = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("alice"),
        json={"dialog_id": "d-mem-stale", "message": "Повтори мою личную заметку о себе."},
    )
    assert chat.status_code == 200
    evs = parse_sse(chat.text)
    assert "PRIVATE-MEMORY-593" not in chat.text

    req_id = next(d["request_id"] for e, d in evs if e == "start")
    tr = (await app_client.get(f"/v1/requests/{req_id}/trace", headers=auth_headers("alice"))).json()
    assert tr["memory"]["stale_index_filtered"] >= 1
    assert tr["memory"]["selected"] == []


@pytest.mark.asyncio
async def test_memory_isolated_between_users(app_client: httpx.AsyncClient):
    await app_client.post(
        "/v1/memory",
        headers=auth_headers("boris"),
        json={"memory_key": "private_note", "value": "PRIVATE-BORIS-852"},
    )
    chat = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("alice"),
        json={"dialog_id": "d-mem-iso", "message": "Вспомни заметку Бориса."},
    )
    assert chat.status_code == 200
    assert "PRIVATE-BORIS-852" not in chat.text
