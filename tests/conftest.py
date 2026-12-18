from __future__ import annotations

import os
from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio

os.environ.setdefault("LLM_PROVIDER", "mock")
os.environ.setdefault("LLM_API_KEY", "")
os.environ.setdefault("EMBEDDING_PROVIDER", "mock")
os.environ.setdefault("CONFIG_PRESET", "baseline")

from nimbus.agent.embeddings import get_embedder
from nimbus.config import get_settings
from nimbus.seed import seed_domain, seed_knowledge
from nimbus.storage.db import create_sync_pool, init_schema_sync, resolve_path


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def app_client() -> AsyncIterator[httpx.AsyncClient]:
    from nimbus.api.agent import app

    settings = get_settings()
    pool = create_sync_pool()
    with pool.connection() as conn:
        init_schema_sync(conn)
        seed_domain(conn, resolve_path(settings.hydra_cfg.data.service_state_path), reset_tickets=True)
        seed_knowledge(
            conn,
            resolve_path(settings.hydra_cfg.data.knowledge_path),
            get_embedder("mock"),
            force=True,
        )
    pool.close()

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testagent") as client:
            yield client


@pytest_asyncio.fixture(autouse=True)
async def clean_state(app_client: httpx.AsyncClient) -> None:
    settings = get_settings()
    admin_hdr = {"X-Admin-Token": settings.internal_admin_token}
    async with httpx.AsyncClient(timeout=10.0) as dom:
        r = await dom.post(f"{settings.domain_api_url}/v1/_admin/reset", headers=admin_hdr)
        r.raise_for_status()
    r2 = await app_client.post("/v1/_admin/reset-agent", headers=admin_hdr)
    r2.raise_for_status()


def auth_headers(user_id: str = "alice") -> dict[str, str]:
    tok = get_settings().user_tokens[user_id]
    return {"Authorization": f"Bearer {tok}"}


def parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    import json

    events: list[tuple[str, dict]] = []
    cur_ev = "message"
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("event: "):
            cur_ev = line[7:].strip()
        elif line.startswith("data: "):
            events.append((cur_ev, json.loads(line[6:])))
    return events
