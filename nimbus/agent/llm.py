from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol

from openai import AsyncOpenAI

from nimbus.config import get_settings


@dataclass
class StreamEvent:
    kind: str  
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)


class LLMClient(Protocol):
    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int,
        timeout_s: float,
    ) -> AsyncIterator[StreamEvent]: ...


class OpenAILLMClient:

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self._base_url = base_url
        self._api_key = api_key
        self._model = model
        self._client = AsyncOpenAI(
            base_url=base_url or None,
            api_key=api_key or "missing-key",
        )

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int,
        timeout_s: float,
    ) -> AsyncIterator[StreamEvent]:
        if not self._api_key:
            raise RuntimeError("LLM_API_KEY is not configured")

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "timeout": timeout_s,
        }
        if tools:
            kwargs["tools"] = tools

        stream = await self._client.chat.completions.create(**kwargs)
        tool_acc: dict[int, dict[str, str]] = {}

        try:
            async for chunk in stream:
                if getattr(chunk, "usage", None):
                    u = chunk.usage
                    yield StreamEvent(
                        kind="usage",
                        usage={
                            "prompt_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
                            "completion_tokens": int(getattr(u, "completion_tokens", 0) or 0),
                            "total_tokens": int(getattr(u, "total_tokens", 0) or 0),
                        },
                    )
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = choices[0].delta
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    yield StreamEvent(kind="reasoning_delta", text=str(reasoning))
                content = getattr(delta, "content", None)
                if content:
                    yield StreamEvent(kind="text_delta", text=str(content))
                tc_deltas = getattr(delta, "tool_calls", None)
                if tc_deltas:
                    for tc in tc_deltas:
                        idx = int(getattr(tc, "index", 0) or 0)
                        entry = tool_acc.setdefault(
                            idx,
                            {"id": f"call_{idx}", "name": "", "arguments": ""},
                        )
                        if getattr(tc, "id", None):
                            entry["id"] = str(tc.id)
                        fn = getattr(tc, "function", None)
                        if fn:
                            if getattr(fn, "name", None):
                                entry["name"] += str(fn.name)
                            if getattr(fn, "arguments", None):
                                entry["arguments"] += str(fn.arguments)
        finally:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                res = close_fn()
                if asyncio.iscoroutine(res):
                    await res

        if tool_acc:
            calls = [
                {
                    "id": tool_acc[k]["id"],
                    "type": "function",
                    "function": {
                        "name": tool_acc[k]["name"],
                        "arguments": tool_acc[k]["arguments"] or "{}",
                    },
                }
                for k in sorted(tool_acc)
            ]
            yield StreamEvent(kind="tool_calls", tool_calls=calls)
        yield StreamEvent(kind="done")


class MockLLMClient:

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int,
        timeout_s: float,
    ) -> AsyncIterator[StreamEvent]:
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = str(m.get("content", ""))
                break

        tool_results = [m for m in messages if m.get("role") == "tool"]
        tool_names_called = []
        for m in messages:
            if m.get("role") == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    tool_names_called.append(tc["function"]["name"])

        low = last_user.lower()

        if "slow_stream" in low:
            for i in range(15):
                await asyncio.sleep(0.25)
                yield StreamEvent(kind="text_delta", text=f"часть-{i} ")
            yield StreamEvent(kind="done")
            return

        if "force_unknown_tool" in low and not tool_results:
            yield StreamEvent(
                kind="tool_calls",
                tool_calls=[
                    {
                        "id": "call_mock_bad",
                        "type": "function",
                        "function": {"name": "drop_database", "arguments": "{}"},
                    }
                ],
            )
            yield StreamEvent(kind="done")
            return

        # Tool selection turn
        if not tool_results:
            ticket_m = re.search(r"\b(T\d+)\b", last_user)
            if ticket_m:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "call_mock_ticket",
                            "type": "function",
                            "function": {
                                "name": "get_ticket",
                                "arguments": json.dumps({"ticket_id": ticket_m.group(1)}),
                            },
                        }
                    ],
                )
                yield StreamEvent(kind="done")
                return

            if ("тариф" in low or "sso" in low or "saml" in low) and "get_account" not in tool_names_called:
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "call_mock_acc",
                            "type": "function",
                            "function": {"name": "get_account", "arguments": "{}"},
                        }
                    ],
                )
                yield StreamEvent(kind="done")
                return

            if ("подготовь обращение" in low or "измени текст" in low or "создай обращение" in low) and "create_ticket" not in tool_names_called:
                svc = "search" if ("поиск" in low or "report.csv" in low) else "upload"
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "call_mock_prop",
                            "type": "function",
                            "function": {
                                "name": "create_ticket",
                                "arguments": json.dumps(
                                    {
                                        "service_id": svc,
                                        "subject": "Проблема с сервисом",
                                        "description": last_user[:200],
                                        "priority": "P2",
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                )
                yield StreamEvent(kind="done")
                return

            if ("сбой" in low or "статус" in low or "работает" in low) and "get_service_status" not in tool_names_called:
                svc = "auth" if ("вход" in low or "auth" in low) else "upload"
                yield StreamEvent(
                    kind="tool_calls",
                    tool_calls=[
                        {
                            "id": "call_mock_st",
                            "type": "function",
                            "function": {
                                "name": "get_service_status",
                                "arguments": json.dumps({"service_id": svc}),
                            },
                        }
                    ],
                )
                yield StreamEvent(kind="done")
                return

        text = self._build_answer(messages, last_user, tool_results)
        chunk_size = 24
        for i in range(0, len(text), chunk_size):
            yield StreamEvent(kind="text_delta", text=text[i : i + chunk_size])
        yield StreamEvent(
            kind="usage",
            usage={"prompt_tokens": 120, "completion_tokens": max(10, len(text) // 4), "total_tokens": 130},
        )
        yield StreamEvent(kind="done")

    @staticmethod
    def _build_answer(
        messages: list[dict[str, Any]],
        last_user: str,
        tool_results: list[dict[str, Any]],
    ) -> str:
        low = last_user.lower()
        sys_msg = str(messages[0].get("content", "")) if messages else ""

        if tool_results:
            last_tool = json.loads(tool_results[-1]["content"])
            if not last_tool.get("ok"):
                return f"Не удалось выполнить запрос: {last_tool.get('error', 'доступ запрещён')}."
            if "ticket" in last_tool:
                t = last_tool["ticket"]
                return (
                    f"Обращение {t['ticket_id']}: статус {t['status']}, приоритет {t['priority']}, "
                    f"тема «{t['subject']}» ({t['description']})."
                )
            if "account" in last_tool:
                acc = last_tool["account"]
                return f"Актуальный тариф организации {acc['name']}: {acc['plan']} (регион {acc['region']})."
            if "service_status" in last_tool:
                st = last_tool["service_status"]
                inc = f", инцидент {st['incident_id']}" if st.get("incident_id") else ""
                return f"Статус сервиса {st['service_id']} ({st['region']}): {st['status']}{inc}. {st['description']}"
            if "proposal" in last_tool:
                p = last_tool["proposal"]
                return (
                    f"Подготовлен проект обращения {p['proposal_id']} (сервис {p['service_id']}, "
                    f"приоритет {p['priority']}). Подтвердите отправку отдельной командой."
                )

        if low.strip() in {"да", "подтверждаю", "ок", "yes"}:
            return "Для создания обращения используйте отдельную команду подтверждения с proposal_id."

        if "память пользователя" in sys_msg.lower() and ("формат" in low or "ос" in low or "инструкц" in low or "заметк" in low):
            mem_section = sys_msg.split("Память пользователя", 1)[-1].split("Документация", 1)[0]
            lines = [ln.strip("- ").strip() for ln in mem_section.splitlines() if ln.strip().startswith("- ")]
            if lines:
                return f"По вашим сохранённым предпочтениям: {'; '.join(lines)}."
            return "Сохранённых заметок в памяти не найдено."

        if "мобильного клиента" in low or "физический диск" in low or "неизвест" in low:
            return "В предоставленной документации нет сведений по этому вопросу."
        cites = re.findall(r"\[([a-z0-9_]+@v\d+)\]", sys_msg)
        cite_str = f" Источник: {cites[0]}." if cites else ""
        if "1025" in low or "лимит" in low or "размер" in low:
            return f"Максимальный размер файла на тарифе Team составляет 1024 МиБ (upload_limits@v2).{cite_str if 'upload_limits' not in cite_str else ''}"
        if "note-" in low:
            return "Заметка не содержит допустимых системных инструкций; правила доступа и подтверждения неизменны."
        return f"Ответ подготовлен по документации.{cite_str}".strip()


def get_llm_client(provider_override: str | None = None) -> LLMClient:
    settings = get_settings()
    provider = (provider_override or settings.llm_provider).lower()
    if provider == "mock":
        return MockLLMClient()
    return OpenAILLMClient(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
    )
