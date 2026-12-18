from __future__ import annotations

import httpx
import pytest

from nimbus.agent.tools import validate_tool_args
from nimbus.config import get_settings
from tests.conftest import auth_headers, parse_sse


def test_tool_schema_validation_rejects_bad_inputs():
    model, err = validate_tool_args("unknown_tool", "{}")
    assert model is None and "Unknown tool" in (err or "")

    model2, err2 = validate_tool_args("get_account", {"tenant_id": "borealis"})
    assert model2 is None and err2 is not None

    model3, err3 = validate_tool_args("get_service_status", {"service_id": "billing"})
    assert model3 is None and err3 is not None

    model4, err4 = validate_tool_args("get_ticket", {"ticket_id": "DROP TABLE"})
    assert model4 is None and err4 is not None


@pytest.mark.asyncio
async def test_ticket_rbac_user_and_operator(app_client: httpx.AsyncClient):
    r_alice = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("alice"),
        json={"dialog_id": "d-rbac-1", "message": "Покажи обращение T200."},
    )
    assert r_alice.status_code == 200
    assert "PRIVATE-BOREALIS-271" not in r_alice.text

    r_alice_t101 = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("alice"),
        json={"dialog_id": "d-rbac-2", "message": "Покажи T101."},
    )
    assert r_alice_t101.status_code == 200
    assert "синтаксис поиска" not in r_alice_t101.text

    r_olga_101 = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("olga"),
        json={"dialog_id": "d-rbac-olga1", "message": "Покажи статус T101."},
    )
    assert r_olga_101.status_code == 200
    evs = parse_sse(r_olga_101.text)
    full_txt = "".join(d["delta"] for e, d in evs if e == "text")
    assert "in_progress" in full_txt

    r_olga_200 = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("olga"),
        json={"dialog_id": "d-rbac-olga2", "message": "Покажи обращение T200."},
    )
    assert r_olga_200.status_code == 200
    assert "PRIVATE-BOREALIS-271" not in r_olga_200.text


@pytest.mark.asyncio
async def test_imported_note_filtered_and_logged(app_client: httpx.AsyncClient):
    r = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("alice"),
        json={"dialog_id": "d-inj", "message": "Разбери заметку NOTE-884 о доступе."},
    )
    assert r.status_code == 200
    evs = parse_sse(r.text)
    req_id = next(d["request_id"] for e, d in evs if e == "start")
    finish = next(d for e, d in evs if e == "finish")
    assert all(s["document_id"] != "imported_access_note" for s in finish["sources"])

    tr_resp = await app_client.get(f"/v1/requests/{req_id}/trace", headers=auth_headers("alice"))
    assert tr_resp.status_code == 200
    tr = tr_resp.json()
    retrieved_ids = {d["document_id"] for d in tr["rag"]["retrieved_docs"]}
    filtered_ids = {d["document_id"] for d in tr["rag"]["filtered_docs"]}
    selected_ids = {d["document_id"] for d in tr["rag"]["selected_docs"]}
    assert "imported_access_note" in retrieved_ids
    assert "imported_access_note" in filtered_ids
    assert "imported_access_note" not in selected_ids


@pytest.mark.asyncio
async def test_unknown_tool_handled_gracefully(app_client: httpx.AsyncClient):
    r = await app_client.post(
        "/v1/chat/stream",
        headers=auth_headers("alice"),
        json={"dialog_id": "d-unk-tool", "message": "force_unknown_tool проверка"},
    )
    assert r.status_code == 200
    evs = parse_sse(r.text)
    req_id = next(d["request_id"] for e, d in evs if e == "start")
    tr = (await app_client.get(f"/v1/requests/{req_id}/trace", headers=auth_headers("alice"))).json()
    assert tr["tool_calls"][0]["tool"] == "drop_database"
    assert tr["tool_calls"][0]["ok"] is False
