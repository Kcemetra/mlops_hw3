from __future__ import annotations

import hashlib
import json
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, Header, HTTPException, Query, Response
from pydantic import BaseModel, Field

from nimbus.config import get_settings
from nimbus.seed import seed_domain
from nimbus.storage.db import create_sync_pool, init_schema_sync, resolve_path

ALLOWED_SERVICES = {"upload", "auth", "search"}
ALLOWED_PRIORITIES = {"P1", "P2", "P3"}


class CreateTicketRequest(BaseModel):
    service_id: Literal["upload", "auth", "search"]
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=4000)
    priority: Literal["P1", "P2", "P3"] = "P2"


class FaultArmRequest(BaseModel):
    count: int = Field(default=1, ge=1, le=10)


class FaultState:
    def __init__(self) -> None:
        self.drop_next_write: int = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    pool = create_sync_pool(max_size=10)
    with pool.connection() as conn:
        init_schema_sync(conn)
    app.state.pool = pool
    app.state.faults = FaultState()
    yield
    pool.close()


app = FastAPI(title="NimbusDesk Domain API", version="0.1.0", lifespan=lifespan)


def _require_admin(x_admin_token: str | None) -> None:
    if x_admin_token != get_settings().internal_admin_token:
        raise HTTPException(status_code=403, detail="Admin token required")


def _require_caller(
    x_auth_user_id: str | None,
    x_auth_tenant_id: str | None,
    x_auth_role: str | None,
) -> tuple[str, str, str]:
    if not x_auth_user_id or not x_auth_tenant_id or x_auth_role not in {"user", "operator"}:
        raise HTTPException(status_code=401, detail="Missing trusted identity headers")
    return x_auth_user_id, x_auth_tenant_id, x_auth_role


@app.get("/health")
def health():
    with app.state.pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 AS ok")
            cur.fetchone()
    return {"status": "ok", "service": "domain"}


@app.get("/v1/accounts/{tenant_id}")
def get_account(tenant_id: str):
    with app.state.pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT tenant_id, name, plan, region, storage_used_gib, storage_limit_gib
                FROM domain.accounts
                WHERE tenant_id = %s
                """,
                (tenant_id,),
            )
            row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Account not found")
    return dict(row)


@app.get("/v1/status/{service_id}")
def get_service_status(
    service_id: str,
    region: str = Query(..., pattern="^(eu|us)$"),
):
    if service_id not in ALLOWED_SERVICES:
        raise HTTPException(status_code=400, detail=f"Invalid service_id: {service_id}")
    with app.state.pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT service_id, region, status, incident_id, description
                FROM domain.service_statuses
                WHERE service_id = %s AND region = %s
                """,
                (service_id, region),
            )
            row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Service status not found")
    return dict(row)


@app.get("/v1/tickets/{ticket_id}")
def get_ticket(
    ticket_id: str,
    x_auth_user_id: Annotated[str | None, Header()] = None,
    x_auth_tenant_id: Annotated[str | None, Header()] = None,
    x_auth_role: Annotated[str | None, Header()] = None,
):
    user_id, tenant_id, role = _require_caller(x_auth_user_id, x_auth_tenant_id, x_auth_role)
    with app.state.pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, created_at
                FROM domain.tickets
                WHERE ticket_id = %s
                """,
                (ticket_id,),
            )
            row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Ticket not found")
    allowed = (row["tenant_id"] == tenant_id and row["user_id"] == user_id) or (
        role == "operator" and row["tenant_id"] == tenant_id
    )
    if not allowed:
        raise HTTPException(status_code=403, detail="Access denied to requested ticket")
    out = dict(row)
    out["created_at"] = out["created_at"].isoformat()
    return out


@app.get("/v1/tickets")
def list_tickets(
    x_auth_user_id: Annotated[str | None, Header()] = None,
    x_auth_tenant_id: Annotated[str | None, Header()] = None,
    x_auth_role: Annotated[str | None, Header()] = None,
    x_admin_token: Annotated[str | None, Header()] = None,
):
    with app.state.pool.connection() as conn:
        with conn.cursor() as cur:
            if x_admin_token == get_settings().internal_admin_token:
                cur.execute(
                    """
                    SELECT ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, is_seed, created_at
                    FROM domain.tickets
                    ORDER BY created_at ASC, ticket_id ASC
                    """
                )
            else:
                user_id, tenant_id, role = _require_caller(
                    x_auth_user_id, x_auth_tenant_id, x_auth_role
                )
                if role == "operator":
                    cur.execute(
                        """
                        SELECT ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, is_seed, created_at
                        FROM domain.tickets
                        WHERE tenant_id = %s
                        ORDER BY created_at ASC, ticket_id ASC
                        """,
                        (tenant_id,),
                    )
                else:
                    cur.execute(
                        """
                        SELECT ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, is_seed, created_at
                        FROM domain.tickets
                        WHERE tenant_id = %s AND user_id = %s
                        ORDER BY created_at ASC, ticket_id ASC
                        """,
                        (tenant_id, user_id),
                    )
            rows = cur.fetchall()
    res = []
    for r in rows:
        item = dict(r)
        item["created_at"] = item["created_at"].isoformat()
        res.append(item)
    return {"tickets": res}


@app.post("/v1/tickets")
def create_ticket(
    payload: CreateTicketRequest,
    response: Response,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    x_auth_user_id: Annotated[str | None, Header()] = None,
    x_auth_tenant_id: Annotated[str | None, Header()] = None,
    x_auth_role: Annotated[str | None, Header()] = None,
    x_fault_drop_after_write: Annotated[str | None, Header()] = None,
):
    user_id, tenant_id, _role = _require_caller(x_auth_user_id, x_auth_tenant_id, x_auth_role)
    if not idempotency_key or not idempotency_key.strip():
        raise HTTPException(status_code=400, detail="Idempotency-Key header is required")

    req_hash = hashlib.sha256(
        json.dumps(
            {
                "user_id": user_id,
                "tenant_id": tenant_id,
                "service_id": payload.service_id,
                "subject": payload.subject,
                "description": payload.description,
                "priority": payload.priority,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    should_drop = False
    ticket_out: dict | None = None

    with app.state.pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT ik.request_hash, t.ticket_id, t.user_id, t.tenant_id, t.service_id,
                       t.subject, t.description, t.priority, t.status, t.created_at
                FROM domain.idempotency_keys ik
                JOIN domain.tickets t ON t.ticket_id = ik.ticket_id
                WHERE ik.idempotency_key = %s
                """,
                (idempotency_key,),
            )
            existing = cur.fetchone()
            if existing:
                if existing["request_hash"] != req_hash:
                    raise HTTPException(
                        status_code=409,
                        detail="Idempotency-Key already used with different payload",
                    )
                response.status_code = 200
                return {
                    "ticket_id": existing["ticket_id"],
                    "user_id": existing["user_id"],
                    "tenant_id": existing["tenant_id"],
                    "service_id": existing["service_id"],
                    "subject": existing["subject"],
                    "description": existing["description"],
                    "priority": existing["priority"],
                    "status": existing["status"],
                    "created_at": existing["created_at"].isoformat(),
                    "idempotent_replay": True,
                }

            cur.execute(
                """
                SELECT COALESCE(MAX(SUBSTRING(ticket_id FROM 2)::INTEGER), 299) AS max_num
                FROM domain.tickets
                WHERE ticket_id ~ '^T[0-9]+$'
                """
            )
            next_num = max(300, int(cur.fetchone()["max_num"]) + 1)
            ticket_id = f"T{next_num}"

            cur.execute(
                """
                INSERT INTO domain.tickets
                    (ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, is_seed)
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'open', FALSE)
                RETURNING ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, created_at
                """,
                (
                    ticket_id,
                    user_id,
                    tenant_id,
                    payload.service_id,
                    payload.subject,
                    payload.description,
                    payload.priority,
                ),
            )
            row = cur.fetchone()
            cur.execute(
                """
                INSERT INTO domain.idempotency_keys (idempotency_key, tenant_id, user_id, request_hash, ticket_id)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (idempotency_key, tenant_id, user_id, req_hash, ticket_id),
            )
        conn.commit()
        ticket_out = dict(row)
        ticket_out["created_at"] = ticket_out["created_at"].isoformat()
        ticket_out["idempotent_replay"] = False

    if x_fault_drop_after_write == "1":
        should_drop = True
    elif app.state.faults.drop_next_write > 0:
        app.state.faults.drop_next_write -= 1
        should_drop = True

    if should_drop:
        raise HTTPException(
            status_code=502,
            detail="simulated_lost_response_after_write",
        )

    response.status_code = 201
    return ticket_out


@app.post("/v1/_faults/drop-next-write")
def arm_drop_next_write(
    body: FaultArmRequest | None = None,
    x_admin_token: Annotated[str | None, Header()] = None,
):
    _require_admin(x_admin_token)
    count = body.count if body else 1
    app.state.faults.drop_next_write = count
    return {"armed_drop_next_write": app.state.faults.drop_next_write}


@app.post("/v1/_admin/reset")
def reset_domain_state(x_admin_token: Annotated[str | None, Header()] = None):
    _require_admin(x_admin_token)
    settings = get_settings()
    s_path = resolve_path(settings.hydra_cfg.data.service_state_path)
    app.state.faults.drop_next_write = 0
    with app.state.pool.connection() as conn:
        res = seed_domain(conn, s_path, reset_tickets=True)
    return {"status": "reset", **res}
