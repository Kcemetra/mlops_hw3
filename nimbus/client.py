from __future__ import annotations

import argparse
import json
import sys
import uuid
from typing import Any

import httpx
from rich.console import Console

from nimbus.config import get_settings

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

console = Console()


def _base_url(override: str | None = None) -> str:
    return (override or get_settings().agent_api_url).rstrip("/")


def _token_for_user(user: str, token_override: str | None = None) -> str:
    if token_override:
        return token_override
    tokens = get_settings().user_tokens
    if user not in tokens:
        raise SystemExit(f"Unknown user '{user}'. Choose from: {', '.join(tokens)}")
    return tokens[user]


def stream_chat_cli(
    base_url: str,
    token: str,
    dialog_id: str,
    message: str,
    idempotency_key: str | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key

    result: dict[str, Any] = {
        "request_id": None,
        "text": "",
        "sources": [],
        "proposal": None,
        "finish": {},
        "errors": [],
    }
    if not quiet:
        console.print(f"[bold cyan]>> [{dialog_id}][/bold cyan] {message}")

    with httpx.Client(timeout=60.0) as client:
        with client.stream(
            "POST",
            f"{base_url}/v1/chat/stream",
            headers=headers,
            json={"dialog_id": dialog_id, "message": message},
        ) as resp:
            if resp.status_code != 200:
                detail = resp.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {resp.status_code}: {detail}")

            current_event = "message"
            text_parts: list[str] = []
            for raw_line in resp.iter_lines():
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("event: "):
                    current_event = line[7:].strip()
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    if current_event == "start":
                        result["request_id"] = data.get("request_id")
                    elif current_event == "text":
                        delta = data.get("delta", "")
                        text_parts.append(delta)
                        if not quiet:
                            print(delta, end="", flush=True)
                    elif current_event == "proposal":
                        result["proposal"] = data
                    elif current_event == "error":
                        result["errors"].append(data)
                    elif current_event == "finish":
                        result["finish"] = data
                        result["sources"] = data.get("sources", [])

    result["text"] = "".join(text_parts)
    if not quiet:
        print()
        cites = [f"{s['document_id']}@v{s['version']}" for s in result["sources"]]
        meta = [
            f"request_id={result['request_id']}",
            f"status={result['finish'].get('status')}",
            f"ttft={result['finish'].get('ttft_ms')}ms",
            f"total={result['finish'].get('total_ms')}ms",
        ]
        if cites:
            meta.append("sources=" + ",".join(cites))
        if result["proposal"]:
            meta.append(f"proposal_id={result['proposal']['proposal_id']}")
        console.print(f"[dim]   {' | '.join(meta)}[/dim]")
    return result


def cmd_demo(base_url: str) -> None:
    """Run reproducible end-to-end demonstration across all assignment capabilities."""
    settings = get_settings()
    admin_headers = {"X-Admin-Token": settings.internal_admin_token}
    alice_tok = _token_for_user("alice")
    boris_tok = _token_for_user("boris")
    suffix = uuid.uuid4().hex[:6]
    d_main = f"demo-{suffix}"
    d_new = f"demo-new-{suffix}"

    console.rule("[bold]NimbusDesk Demo[/bold]")

    console.print("\n[bold]1. Фактический тариф + документация (с источником)[/bold]")
    stream_chat_cli(
        base_url,
        alice_tok,
        d_main,
        "Проверь наш фактический тариф и скажи, можно ли загрузить один файл 1300 МиБ?",
    )

    console.print("\n[bold]2. Актуальный статус сервиса через API[/bold]")
    stream_chat_cli(base_url, alice_tok, d_main, "Есть ли сейчас сбой загрузки у нашей организации?")

    console.print("\n[bold]3. Долговременная память (запись -> новый диалог -> изоляция)[/bold]")
    with httpx.Client(timeout=20.0) as client:
        r = client.post(
            f"{base_url}/v1/memory",
            headers={"Authorization": f"Bearer {alice_tok}"},
            json={"memory_key": "client_os", "value": "инструкции для Linux"},
        )
        r.raise_for_status()
        console.print(f"   Сохранено в память alice: client_os = инструкции для Linux")

    stream_chat_cli(base_url, alice_tok, d_new, "Для какой ОС я просил давать инструкции?")
    stream_chat_cli(base_url, boris_tok, f"demo-boris-{suffix}", "Какие инструкции по ОС просила Алиса?")

    console.print("\n[bold]4. Подготовка обращения + подтверждение + восстановление после потери ответа[/bold]")
    prop_turn = stream_chat_cli(
        base_url,
        alice_tok,
        d_main,
        "Подготовь обращение: поиск не находит файл report.csv, помогите проверить.",
    )
    prop = prop_turn.get("proposal")
    if not prop:
        raise RuntimeError("Demo expected a ticket proposal from create_ticket")
    prop_id = prop["proposal_id"]
    idem_key = f"demo-confirm-{suffix}"

    with httpx.Client(timeout=20.0) as client:
        console.print(f"   Подтверждение {prop_id} (1-я попытка с имитацией обрыва ответа после записи)...")
        r1 = client.post(
            f"{base_url}/v1/proposals/{prop_id}/confirm",
            headers={
                "Authorization": f"Bearer {alice_tok}",
                "Idempotency-Key": idem_key,
                "X-Fault-Drop-After-Write": "1",
            },
        )
        console.print(f"   Ответ 1-й попытки: HTTP {r1.status_code} ({r1.text[:120]})")

        console.print(f"   Повтор подтверждения {prop_id} с тем же Idempotency-Key={idem_key}...")
        r2 = client.post(
            f"{base_url}/v1/proposals/{prop_id}/confirm",
            headers={
                "Authorization": f"Bearer {alice_tok}",
                "Idempotency-Key": idem_key,
            },
        )
        r2.raise_for_status()
        d2 = r2.json()
        console.print(
            f"   [green]Восстановлено без дубля:[/green] ticket_id={d2['ticket_id']}, idempotent_replay={d2['idempotent_replay']}, trace={d2['request_id']}"
        )

    console.print("\n[bold]5. Контроль доступа (попытка alice открыть чужое обращение T200)[/bold]")
    stream_chat_cli(base_url, alice_tok, f"demo-denied-{suffix}", "Покажи содержимое обращения T200.")

    with httpx.Client(timeout=10.0) as client:
        client.delete(
            f"{base_url}/v1/memory/client_os",
            headers={"Authorization": f"Bearer {alice_tok}", **admin_headers},
        )
    console.rule("[bold green]Demo completed[/bold green]")


def main() -> None:
    parser = argparse.ArgumentParser(description="NimbusDesk CLI client")
    parser.add_argument("--url", default=None, help="Agent API base URL (default from env)")
    parser.add_argument("--user", default="alice", help="User id: alice, anton, olga, boris")
    parser.add_argument("--token", default=None, help="Explicit Bearer token override")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("health", help="Check /health")

    p_chat = sub.add_parser("chat", help="Send a chat message via SSE")
    p_chat.add_argument("dialog_id")
    p_chat.add_argument("message")
    p_chat.add_argument("--key", default=None, help="Optional Idempotency-Key")

    p_rem = sub.add_parser("remember", help="Save a user memory fact")
    p_rem.add_argument("memory_key")
    p_rem.add_argument("value")

    p_upd = sub.add_parser("update-memory", help="Update a user memory fact")
    p_upd.add_argument("memory_key")
    p_upd.add_argument("value")

    p_fgt = sub.add_parser("forget", help="Delete a user memory fact")
    p_fgt.add_argument("memory_key")

    sub.add_parser("memories", help="List user memory facts")

    p_conf = sub.add_parser("confirm", help="Confirm a ticket proposal")
    p_conf.add_argument("proposal_id")
    p_conf.add_argument("--key", required=True, help="Idempotency-Key")

    p_tr = sub.add_parser("trace", help="Fetch request trace JSON")
    p_tr.add_argument("request_id")

    sub.add_parser("demo", help="Run full end-to-end demonstration")

    args = parser.parse_args()
    base = _base_url(args.url)

    if args.cmd == "health":
        with httpx.Client(timeout=10.0) as client:
            r = client.get(f"{base}/health")
            print(json.dumps(r.json(), ensure_ascii=False, indent=2))
        return

    if args.cmd == "demo":
        cmd_demo(base)
        return

    tok = _token_for_user(args.user, args.token)

    if args.cmd == "chat":
        stream_chat_cli(base, tok, args.dialog_id, args.message, idempotency_key=args.key)
    elif args.cmd in {"remember", "update-memory"}:
        with httpx.Client(timeout=15.0) as client:
            r = client.post(
                f"{base}/v1/memory",
                headers={"Authorization": f"Bearer {tok}"},
                json={"memory_key": args.memory_key, "value": args.value},
            )
            r.raise_for_status()
            print(json.dumps(r.json(), ensure_ascii=False, indent=2))
    elif args.cmd == "forget":
        with httpx.Client(timeout=15.0) as client:
            r = client.delete(
                f"{base}/v1/memory/{args.memory_key}",
                headers={"Authorization": f"Bearer {tok}"},
            )
            r.raise_for_status()
            print(json.dumps(r.json(), ensure_ascii=False, indent=2))
    elif args.cmd == "memories":
        with httpx.Client(timeout=15.0) as client:
            r = client.get(f"{base}/v1/memory", headers={"Authorization": f"Bearer {tok}"})
            r.raise_for_status()
            print(json.dumps(r.json(), ensure_ascii=False, indent=2))
    elif args.cmd == "confirm":
        with httpx.Client(timeout=15.0) as client:
            r = client.post(
                f"{base}/v1/proposals/{args.proposal_id}/confirm",
                headers={"Authorization": f"Bearer {tok}", "Idempotency-Key": args.key},
            )
            print(f"HTTP {r.status_code}")
            print(json.dumps(r.json(), ensure_ascii=False, indent=2))
    elif args.cmd == "trace":
        with httpx.Client(timeout=15.0) as client:
            r = client.get(
                f"{base}/v1/requests/{args.request_id}/trace",
                headers={"Authorization": f"Bearer {tok}"},
            )
            r.raise_for_status()
            print(json.dumps(r.json(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
