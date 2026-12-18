from __future__ import annotations

import httpx
import pytest

from nimbus.config import get_settings
from tests.conftest import auth_headers, parse_sse


async def _get_all_tickets() -> list[dict]:
    settings = get_settings()
    async with httpx.AsyncClient(timeout=10.0) as dom:
        r = await dom.get(
            f"{settings.domain_api_url}/v1/tickets",
            headers={"X-Admin-Token": settings.internal_admin_token},
        )
        r.raise_for_status()
        return r.json()["tickets"]


@pytest.mark.asyncio
async def test_proposal_without_confirm_and_plain_yes_creates_no_ticket(app_client: httpx.AsyncClient):
    before = len(await _get_all_tickets())

    r1 = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("alice"),
        json={"dialog_id": "d-prop-1", "message": "Подготовь обращение: медленная загрузка."},
    )
    assert r1.status_code == 200
    evs = parse_sse(r1.text)
    prop = next(d for e, d in evs if e == "proposal")
    assert prop["status"] == "pending"

    r2 = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("alice"),
        json={"dialog_id": "d-prop-1", "message": "да"},
    )
    assert r2.status_code == 200
    after = len(await _get_all_tickets())
    assert after == before


@pytest.mark.asyncio
async def test_modified_proposal_supersedes_previous(app_client: httpx.AsyncClient):
    before = len(await _get_all_tickets())

    r1 = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("alice"),
        json={"dialog_id": "d-prop-mod", "message": "Подготовь обращение: загрузка медленная."},
    )
    orig = next(d for e, d in parse_sse(r1.text) if e == "proposal")

    r2 = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("alice"),
        json={"dialog_id": "d-prop-mod", "message": "Измени текст: поиск не находит report.csv."},
    )
    newer = next(d for e, d in parse_sse(r2.text) if e == "proposal")
    assert newer["proposal_id"] != orig["proposal_id"]

    c_old = await app_client.post(
        f"/v1/proposals/{orig['proposal_id']}/confirm",
        headers={**auth_headers("alice"), "Idempotency-Key": "confirm-old-1"},
    )
    assert c_old.status_code == 409
    assert len(await _get_all_tickets()) == before


@pytest.mark.asyncio
async def test_lost_write_response_once_recovers_same_ticket_id(app_client: httpx.AsyncClient):
    before = len(await _get_all_tickets())

    r = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("alice"),
        json={"dialog_id": "d-prop-lost", "message": "Подготовь обращение: поиск не работает."},
    )
    prop = next(d for e, d in parse_sse(r.text) if e == "proposal")
    pid = prop["proposal_id"]

    c1 = await app_client.post(
        f"/v1/proposals/{pid}/confirm",
        headers={
            **auth_headers("alice"),
            "Idempotency-Key": "lost-retry-key",
            "X-Fault-Drop-After-Write": "1",
        },
    )
    assert c1.status_code == 502

    c2 = await app_client.post(
        f"/v1/proposals/{pid}/confirm",
        headers={**auth_headers("alice"), "Idempotency-Key": "lost-retry-key"},
    )
    assert c2.status_code == 200
    d2 = c2.json()
    assert d2["idempotent_replay"] is True
    assert d2["ticket_id"].startswith("T")

    c3 = await app_client.post(
        f"/v1/proposals/{pid}/confirm",
        headers={**auth_headers("alice"), "Idempotency-Key": "lost-retry-key"},
    )
    assert c3.status_code == 200
    assert c3.json()["ticket_id"] == d2["ticket_id"]

    after_tickets = await _get_all_tickets()
    assert len(after_tickets) == before + 1
