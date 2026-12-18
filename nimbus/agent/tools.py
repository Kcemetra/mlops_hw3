from __future__ import annotations

import hashlib
import json
from typing import Any, Literal
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nimbus.agent.embeddings import Embedder
from nimbus.agent.retrieval import search_knowledge_chunks
from nimbus.config import AuthIdentity, get_settings


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchKnowledgeArgs(_StrictModel):
    query: str = Field(min_length=1, max_length=500)


class GetAccountArgs(_StrictModel):
    pass


class GetServiceStatusArgs(_StrictModel):
    service_id: Literal["upload", "auth", "search"]


class GetTicketArgs(_StrictModel):
    ticket_id: str = Field(min_length=2, max_length=32, pattern=r"^T[0-9]+$")


class CreateTicketArgs(_StrictModel):
    service_id: Literal["upload", "auth", "search"]
    subject: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=5, max_length=2000)
    priority: Literal["P1", "P2", "P3"] = "P2"


OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Поиск в действующей общедоступной базе знаний NimbusDesk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Поисковый запрос по документации NimbusDesk.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_account",
            "description": "Получить фактический тариф, регион и квоту текущей организации пользователя из API.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_service_status",
            "description": "Проверить текущее состояние сервиса NimbusDesk (upload, auth или search) в регионе организации.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_id": {
                        "type": "string",
                        "enum": ["upload", "auth", "search"],
                        "description": "Идентификатор сервиса.",
                    }
                },
                "required": ["service_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ticket",
            "description": "Получить статус и детали обращения пользователя по идентификатору (например T100).",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "type": "string",
                        "description": "Идентификатор обращения, например T100.",
                    }
                },
                "required": ["ticket_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": "Подготовить проект (proposal) нового обращения в поддержку. НЕ отправляет обращение без отдельного подтверждения пользователя.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_id": {
                        "type": "string",
                        "enum": ["upload", "auth", "search"],
                    },
                    "subject": {"type": "string", "description": "Краткая тема обращения."},
                    "description": {"type": "string", "description": "Подробное описание проблемы."},
                    "priority": {
                        "type": "string",
                        "enum": ["P1", "P2", "P3"],
                        "default": "P2",
                    },
                },
                "required": ["service_id", "subject", "description"],
                "additionalProperties": False,
            },
        },
    },
]

TOOLS_SCHEMA_HASH = hashlib.sha256(
    json.dumps(OPENAI_TOOLS, sort_keys=True, ensure_ascii=False).encode("utf-8")
).hexdigest()[:12]

_VALIDATORS: dict[str, type[BaseModel]] = {
    "search_knowledge": SearchKnowledgeArgs,
    "get_account": GetAccountArgs,
    "get_service_status": GetServiceStatusArgs,
    "get_ticket": GetTicketArgs,
    "create_ticket": CreateTicketArgs,
}


def validate_tool_args(name: str, raw_args: str | dict[str, Any]) -> tuple[BaseModel | None, str | None]:
    if name not in _VALIDATORS:
        return None, f"Unknown tool: {name}"
    try:
        parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        if not isinstance(parsed, dict):
            return None, "Tool arguments must be a JSON object"
        model = _VALIDATORS[name].model_validate(parsed)
        return model, None
    except (json.JSONDecodeError, ValidationError) as exc:
        return None, f"Invalid arguments for {name}: {exc}"


async def execute_tool(
    name: str,
    raw_args: str | dict[str, Any],
    identity: AuthIdentity,
    dialog_id: str,
    sync_pool,
    embedder: Embedder,
    http_client: httpx.AsyncClient,
    rerank_lexical_weight: float,
    fetch_k: int,
    top_k: int,
) -> dict[str, Any]:
    args_model, err = validate_tool_args(name, raw_args)
    if err or args_model is None:
        return {"ok": False, "error": err or "Validation failed"}

    settings = get_settings()
    domain_url = settings.domain_api_url
    auth_headers = {
        "X-Auth-User-Id": identity.user_id,
        "X-Auth-Tenant-Id": identity.tenant_id,
        "X-Auth-Role": identity.role,
    }

    if name == "search_knowledge":
        assert isinstance(args_model, SearchKnowledgeArgs)
        with sync_pool.connection() as conn:
            res = search_knowledge_chunks(
                conn,
                embedder,
                args_model.query,
                fetch_k=fetch_k,
                top_k=top_k,
                rerank_lexical_weight=rerank_lexical_weight,
            )
        passages = [
            {
                "citation": f"{c['document_id']}@v{c['version']}",
                "document_id": c["document_id"],
                "version": c["version"],
                "title": c["title"],
                "text": c["text"],
                "score": c["final_score"],
            }
            for c in res["chunks"]
        ]
        return {
            "ok": True,
            "passages": passages,
            "retrieved_docs": res["retrieved_docs"],
            "filtered_docs": res["filtered_docs"],
            "selected_docs": res["selected_docs"],
        }

    if name == "get_account":
        try:
            resp = await http_client.get(f"{domain_url}/v1/accounts/{identity.tenant_id}")
            if resp.status_code != 200:
                return {"ok": False, "status_code": resp.status_code, "error": resp.text}
            return {"ok": True, "account": resp.json()}
        except httpx.HTTPError as exc:
            return {"ok": False, "error": f"Domain API error: {exc}"}

    if name == "get_service_status":
        assert isinstance(args_model, GetServiceStatusArgs)
        try:
            acc_resp = await http_client.get(f"{domain_url}/v1/accounts/{identity.tenant_id}")
            if acc_resp.status_code != 200:
                return {"ok": False, "error": "Failed to resolve tenant region"}
            region = acc_resp.json()["region"]
            st_resp = await http_client.get(
                f"{domain_url}/v1/status/{args_model.service_id}",
                params={"region": region},
            )
            if st_resp.status_code != 200:
                return {"ok": False, "status_code": st_resp.status_code, "error": st_resp.text}
            return {"ok": True, "service_status": st_resp.json()}
        except httpx.HTTPError as exc:
            return {"ok": False, "error": f"Domain API error: {exc}"}

    if name == "get_ticket":
        assert isinstance(args_model, GetTicketArgs)
        try:
            resp = await http_client.get(
                f"{domain_url}/v1/tickets/{args_model.ticket_id}",
                headers=auth_headers,
            )
            if resp.status_code != 200:
                detail = resp.json().get("detail") if "application/json" in resp.headers.get("content-type", "") else resp.text
                return {"ok": False, "status_code": resp.status_code, "error": detail}
            return {"ok": True, "ticket": resp.json()}
        except httpx.HTTPError as exc:
            return {"ok": False, "error": f"Domain API error: {exc}"}

    if name == "create_ticket":
        assert isinstance(args_model, CreateTicketArgs)
        proposal_id = f"prop_{uuid4().hex[:10]}"
        content_hash = hashlib.sha256(
            json.dumps(
                {
                    "service_id": args_model.service_id,
                    "subject": args_model.subject,
                    "description": args_model.description,
                    "priority": args_model.priority,
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        with sync_pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE proposals
                    SET status = 'superseded', updated_at = NOW()
                    WHERE user_id = %s AND dialog_id = %s AND status = 'pending'
                    """,
                    (identity.user_id, dialog_id),
                )
                cur.execute(
                    """
                    INSERT INTO proposals
                        (proposal_id, user_id, tenant_id, dialog_id, service_id, subject, description, priority, content_hash, status)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending')
                    """,
                    (
                        proposal_id,
                        identity.user_id,
                        identity.tenant_id,
                        dialog_id,
                        args_model.service_id,
                        args_model.subject,
                        args_model.description,
                        args_model.priority,
                        content_hash,
                    ),
                )
            conn.commit()
        proposal_obj = {
            "proposal_id": proposal_id,
            "service_id": args_model.service_id,
            "subject": args_model.subject,
            "description": args_model.description,
            "priority": args_model.priority,
            "status": "pending",
        }
        return {
            "ok": True,
            "proposal": proposal_obj,
            "note": "Создан только проект обращения (proposal). Для отправки нужно отдельное подтверждение пользователя.",
        }

    return {"ok": False, "error": f"Unhandled tool: {name}"}
