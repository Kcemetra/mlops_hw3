from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from nimbus.agent.embeddings import get_embedder
from nimbus.agent.engine import (
    EngineContext,
    prepare_agent_turn,
    stream_prepared_turn,
)
from nimbus.agent.llm import get_llm_client
from nimbus.agent.retrieval import delete_memory, list_memories, upsert_memory
from nimbus.agent.tools import TOOLS_SCHEMA_HASH
from nimbus.config import AuthIdentity, get_settings, get_version_metadata, redact_secrets
from nimbus.storage.db import create_sync_pool, init_schema_sync

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatStreamRequest(BaseModel):
    dialog_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=8000)


class MemoryUpsertRequest(BaseModel):
    memory_key: str = Field(min_length=1, max_length=128)
    value: str = Field(min_length=1, max_length=2000)


class MemoryUpdateBody(BaseModel):
    value: str = Field(min_length=1, max_length=2000)


def _get_identity(
    authorization: Annotated[str | None, Header()] = None,
) -> AuthIdentity:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization.split(" ", 1)[1].strip()
    identity = get_settings().token_map.get(token)
    if identity is None:
        raise HTTPException(status_code=401, detail="Invalid access token")
    return identity


def _is_admin(x_admin_token: str | None) -> bool:
    return bool(x_admin_token and x_admin_token == get_settings().internal_admin_token)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    pool = create_sync_pool(max_size=24)
    with pool.connection() as conn:
        init_schema_sync(conn)
    embedder = get_embedder()
    llm = get_llm_client()
    http_client = httpx.AsyncClient(timeout=float(settings.hydra_cfg.runtime.domain_timeout_s))
    app.state.engine_ctx = EngineContext(
        sync_pool=pool,
        embedder=embedder,
        llm=llm,
        http_client=http_client,
    )
    yield
    await http_client.aclose()
    pool.close()


app = FastAPI(title="NimbusDesk Agent API", version="0.1.0", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/health")
async def health():
    settings = get_settings()
    ctx: EngineContext = app.state.engine_ctx
    pg_ok = False
    pgvector_ok = False
    active_chunks = 0
    active_gen = None
    domain_ok = False

    try:
        with ctx.sync_pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 AS ok")
                pg_ok = cur.fetchone()["ok"] == 1
                cur.execute("SELECT '[1,0]'::vector <=> '[1,0]'::vector AS dist")
                pgvector_ok = cur.fetchone()["dist"] is not None
                cur.execute(
                    """
                    SELECT kg.generation_id, COUNT(kc.chunk_id) AS chunks
                    FROM knowledge_generations kg
                    LEFT JOIN knowledge_chunks kc ON kc.generation_id = kg.generation_id
                    WHERE kg.is_active = TRUE
                    GROUP BY kg.generation_id
                    LIMIT 1
                    """
                )
                row = cur.fetchone()
                if row:
                    active_gen = int(row["generation_id"])
                    active_chunks = int(row["chunks"])
    except Exception:
        pg_ok = False

    try:
        resp = await ctx.http_client.get(f"{settings.domain_api_url}/health")
        domain_ok = resp.status_code == 200
    except Exception:
        domain_ok = False

    status = "ok" if (pg_ok and pgvector_ok and domain_ok) else "degraded"
    return {
        "status": status,
        "postgres": pg_ok,
        "pgvector": pgvector_ok,
        "domain_api": domain_ok,
        "knowledge_generation": active_gen,
        "knowledge_chunks": active_chunks,
        "llm_provider": settings.llm_provider,
        "llm_configured": bool(settings.llm_api_key) or settings.llm_provider == "mock",
        "llm_model": settings.llm_model,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "config_preset": settings.config_preset,
        "version": get_version_metadata(TOOLS_SCHEMA_HASH),
    }


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/auth/me")
def whoami(identity: Annotated[AuthIdentity, Depends(_get_identity)]):
    return {
        "user_id": identity.user_id,
        "tenant_id": identity.tenant_id,
        "role": identity.role,
    }


@app.post("/v1/chat/stream")
async def chat_stream(
    body: ChatStreamRequest,
    request: Request,
    identity: Annotated[AuthIdentity, Depends(_get_identity)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
):
    ctx: EngineContext = app.state.engine_ctx
    turn = prepare_agent_turn(
        ctx=ctx,
        identity=identity,
        dialog_id=body.dialog_id,
        message=body.message,
        idempotency_key=idempotency_key,
    )
    return StreamingResponse(
        stream_prepared_turn(ctx, turn, http_request=request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Request-Id": turn.request_id,
        },
    )


@app.get("/v1/dialogs/{dialog_id}")
def get_dialog(
    dialog_id: str,
    identity: Annotated[AuthIdentity, Depends(_get_identity)],
):
    ctx: EngineContext = app.state.engine_ctx
    with ctx.sync_pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, request_id, role, content, sources, created_at
                FROM messages
                WHERE user_id = %s AND dialog_id = %s
                ORDER BY id ASC
                """,
                (identity.user_id, dialog_id),
            )
            msgs = []
            for r in cur.fetchall():
                item = dict(r)
                item["created_at"] = item["created_at"].isoformat()
                msgs.append(item)
            cur.execute(
                """
                SELECT proposal_id, service_id, subject, description, priority, status, ticket_id, created_at
                FROM proposals
                WHERE user_id = %s AND dialog_id = %s
                ORDER BY created_at DESC
                """,
                (identity.user_id, dialog_id),
            )
            props = []
            for r in cur.fetchall():
                item = dict(r)
                item["created_at"] = item["created_at"].isoformat()
                props.append(item)
    return {"dialog_id": dialog_id, "user_id": identity.user_id, "messages": msgs, "proposals": props}


@app.get("/v1/requests/{request_id}")
def get_request_status(
    request_id: str,
    authorization: Annotated[str | None, Header()] = None,
    x_admin_token: Annotated[str | None, Header()] = None,
):
    ctx: EngineContext = app.state.engine_ctx
    admin = _is_admin(x_admin_token)
    identity = None if admin else _get_identity(authorization)

    with ctx.sync_pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT request_id, user_id, tenant_id, dialog_id, status, config_version,
                       final_text, sources, proposal, error_code, error_message, ttft_ms, total_ms,
                       created_at, finished_at
                FROM agent_requests
                WHERE request_id = %s
                """,
                (request_id,),
            )
            row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Request not found")
    if not admin and identity is not None and row["user_id"] != identity.user_id:
        raise HTTPException(status_code=403, detail="Access denied")
    out = dict(row)
    out["created_at"] = out["created_at"].isoformat() if out["created_at"] else None
    out["finished_at"] = out["finished_at"].isoformat() if out["finished_at"] else None
    return out


@app.get("/v1/requests/{request_id}/trace")
def get_request_trace(
    request_id: str,
    authorization: Annotated[str | None, Header()] = None,
    x_admin_token: Annotated[str | None, Header()] = None,
):
    ctx: EngineContext = app.state.engine_ctx
    admin = _is_admin(x_admin_token)
    identity = None if admin else _get_identity(authorization)

    with ctx.sync_pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT ar.user_id, rt.trace
                FROM request_traces rt
                JOIN agent_requests ar ON ar.request_id = rt.request_id
                WHERE rt.request_id = %s
                """,
                (request_id,),
            )
            row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Trace not found")
    if not admin and identity is not None and row["user_id"] != identity.user_id:
        raise HTTPException(status_code=403, detail="Access denied")
    return row["trace"]


@app.get("/v1/memory")
def get_memories(identity: Annotated[AuthIdentity, Depends(_get_identity)]):
    ctx: EngineContext = app.state.engine_ctx
    with ctx.sync_pool.connection() as conn:
        items = list_memories(conn, identity.user_id)
    return {"user_id": identity.user_id, "facts": items}


@app.post("/v1/memory")
def create_or_update_memory(
    body: MemoryUpsertRequest,
    identity: Annotated[AuthIdentity, Depends(_get_identity)],
):
    ctx: EngineContext = app.state.engine_ctx
    with ctx.sync_pool.connection() as conn:
        fact = upsert_memory(
            conn,
            ctx.embedder,
            identity.user_id,
            identity.tenant_id,
            body.memory_key,
            body.value,
        )
    return {"fact": fact}


@app.put("/v1/memory/{memory_key}")
def update_memory_by_key(
    memory_key: str,
    body: MemoryUpdateBody,
    identity: Annotated[AuthIdentity, Depends(_get_identity)],
):
    ctx: EngineContext = app.state.engine_ctx
    with ctx.sync_pool.connection() as conn:
        fact = upsert_memory(
            conn,
            ctx.embedder,
            identity.user_id,
            identity.tenant_id,
            memory_key,
            body.value,
        )
    return {"fact": fact}


@app.delete("/v1/memory/{memory_key}")
def remove_memory(
    memory_key: str,
    identity: Annotated[AuthIdentity, Depends(_get_identity)],
    simulate_stale_index: bool = Query(default=False),
    x_admin_token: Annotated[str | None, Header()] = None,
):
    if simulate_stale_index and not _is_admin(x_admin_token):
        raise HTTPException(status_code=403, detail="Admin token required for fault simulation")
    ctx: EngineContext = app.state.engine_ctx
    with ctx.sync_pool.connection() as conn:
        res = delete_memory(
            conn,
            identity.user_id,
            memory_key,
            simulate_stale_index=simulate_stale_index,
        )
    return res


@app.post("/v1/proposals/{proposal_id}/confirm")
async def confirm_proposal(
    proposal_id: str,
    identity: Annotated[AuthIdentity, Depends(_get_identity)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    x_fault_drop_after_write: Annotated[str | None, Header()] = None,
):
    if not idempotency_key or not idempotency_key.strip():
        raise HTTPException(status_code=400, detail="Idempotency-Key header is required")

    ctx: EngineContext = app.state.engine_ctx
    settings = get_settings()
    t0 = time.perf_counter()
    confirm_req_id = f"req_conf_{uuid4().hex[:10]}"
    version_meta = get_version_metadata(TOOLS_SCHEMA_HASH)

    with ctx.sync_pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT proposal_id, user_id, tenant_id, dialog_id, service_id, subject,
                       description, priority, status, ticket_id, confirm_idempotency_key
                FROM proposals
                WHERE proposal_id = %s
                """,
                (proposal_id,),
            )
            prop = cur.fetchone()

    if not prop:
        raise HTTPException(status_code=404, detail="Proposal not found")
    if prop["user_id"] != identity.user_id:
        raise HTTPException(status_code=403, detail="Proposal belongs to another user")
    if prop["status"] == "superseded":
        raise HTTPException(
            status_code=409,
            detail="Proposal was superseded by a newer draft and cannot be confirmed",
        )
    if prop["status"] == "confirmed":
        if prop["confirm_idempotency_key"] == idempotency_key:
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            _record_confirm_trace(
                ctx.sync_pool,
                confirm_req_id,
                identity,
                prop["dialog_id"],
                proposal_id,
                idempotency_key,
                version_meta,
                status="completed",
                ticket_id=prop["ticket_id"],
                domain_status=200,
                idempotent_replay=True,
                total_ms=total_ms,
                error=None,
            )
            return {
                "request_id": confirm_req_id,
                "status": "confirmed",
                "proposal_id": proposal_id,
                "ticket_id": prop["ticket_id"],
                "idempotent_replay": True,
            }
        raise HTTPException(
            status_code=409,
            detail="Proposal already confirmed with a different Idempotency-Key",
        )

    domain_idem_key = f"proposal:{proposal_id}"
    headers = {
        "Idempotency-Key": domain_idem_key,
        "X-Auth-User-Id": identity.user_id,
        "X-Auth-Tenant-Id": identity.tenant_id,
        "X-Auth-Role": identity.role,
    }
    if x_fault_drop_after_write == "1":
        headers["X-Fault-Drop-After-Write"] = "1"

    payload = {
        "service_id": prop["service_id"],
        "subject": prop["subject"],
        "description": prop["description"],
        "priority": prop["priority"],
    }

    try:
        resp = await ctx.http_client.post(
            f"{settings.domain_api_url}/v1/tickets",
            headers=headers,
            json=payload,
        )
    except httpx.HTTPError as exc:
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _record_confirm_trace(
            ctx.sync_pool,
            confirm_req_id,
            identity,
            prop["dialog_id"],
            proposal_id,
            idempotency_key,
            version_meta,
            status="failed",
            ticket_id=None,
            domain_status=502,
            idempotent_replay=False,
            total_ms=total_ms,
            error=str(exc),
        )
        raise HTTPException(
            status_code=502,
            detail={"message": f"Domain write failure: {exc}", "request_id": confirm_req_id},
        )

    if resp.status_code not in {200, 201}:
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        detail_txt = resp.text
        _record_confirm_trace(
            ctx.sync_pool,
            confirm_req_id,
            identity,
            prop["dialog_id"],
            proposal_id,
            idempotency_key,
            version_meta,
            status="failed",
            ticket_id=None,
            domain_status=resp.status_code,
            idempotent_replay=False,
            total_ms=total_ms,
            error=detail_txt,
        )
        raise HTTPException(
            status_code=502 if resp.status_code >= 500 else resp.status_code,
            detail={"message": detail_txt, "request_id": confirm_req_id},
        )

    ticket_data = resp.json()
    ticket_id = ticket_data["ticket_id"]
    replay = bool(ticket_data.get("idempotent_replay", False))

    with ctx.sync_pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE proposals
                SET status = 'confirmed',
                    ticket_id = %s,
                    confirm_idempotency_key = %s,
                    updated_at = NOW()
                WHERE proposal_id = %s
                """,
                (ticket_id, idempotency_key, proposal_id),
            )
        conn.commit()

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    _record_confirm_trace(
        ctx.sync_pool,
        confirm_req_id,
        identity,
        prop["dialog_id"],
        proposal_id,
        idempotency_key,
        version_meta,
        status="completed",
        ticket_id=ticket_id,
        domain_status=resp.status_code,
        idempotent_replay=replay,
        total_ms=total_ms,
        error=None,
    )
    return {
        "request_id": confirm_req_id,
        "status": "confirmed",
        "proposal_id": proposal_id,
        "ticket_id": ticket_id,
        "idempotent_replay": replay,
    }


def _record_confirm_trace(
    sync_pool,
    request_id: str,
    identity: AuthIdentity,
    dialog_id: str,
    proposal_id: str,
    idempotency_key: str,
    version_meta: dict[str, Any],
    status: str,
    ticket_id: str | None,
    domain_status: int,
    idempotent_replay: bool,
    total_ms: float,
    error: str | None,
) -> None:
    trace_obj = redact_secrets(
        {
            "request_id": request_id,
            "kind": "confirm_proposal",
            "user_id": identity.user_id,
            "tenant_id": identity.tenant_id,
            "dialog_id": dialog_id,
            "proposal_id": proposal_id,
            "idempotency_key": idempotency_key,
            "domain_idempotency_key": f"proposal:{proposal_id}",
            "domain_http_status": domain_status,
            "idempotent_replay": idempotent_replay,
            "ticket_id": ticket_id,
            "status": status,
            "error": error,
            "total_ms": total_ms,
            "version": version_meta,
        }
    )
    with sync_pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO agent_requests
                    (request_id, user_id, tenant_id, dialog_id, status, config_version, final_text, error_code, error_message, total_ms, finished_at)
                VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, NOW())
                """,
                (
                    request_id,
                    identity.user_id,
                    identity.tenant_id,
                    dialog_id,
                    status,
                    json.dumps(version_meta),
                    ticket_id,
                    "lost_write_response" if status == "failed" else None,
                    error,
                    total_ms,
                ),
            )
            cur.execute(
                """
                INSERT INTO request_traces (request_id, trace)
                VALUES (%s, %s::jsonb)
                """,
                (request_id, json.dumps(trace_obj, ensure_ascii=False)),
            )
        conn.commit()


@app.post("/v1/_admin/reset-agent")
def reset_agent_state(x_admin_token: Annotated[str | None, Header()] = None):
    if not _is_admin(x_admin_token):
        raise HTTPException(status_code=403, detail="Admin token required")
    ctx: EngineContext = app.state.engine_ctx
    with ctx.sync_pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "TRUNCATE TABLE request_traces, agent_requests, messages, dialogs, proposals, memory_index, memory_facts RESTART IDENTITY CASCADE"
            )
        conn.commit()
    return {"status": "agent_state_reset"}
