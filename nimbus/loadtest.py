from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from nimbus.agent.tools import TOOLS_SCHEMA_HASH
from nimbus.config import ROOT_DIR, get_settings, get_version_metadata

MIXED_WORKLOAD = [
    ("alice", "Максимальный размер одного файла на тарифе Team?"),
    ("boris", "Проверь наш фактический тариф в организации."),
    ("alice", "Сколько дней хранятся удалённые файлы на Business?"),
    ("alice", "Есть ли сейчас сбой загрузки у нашей организации?"),
    ("boris", "Что происходит с моим обращением T200?"),
    ("alice", "Поддерживает ли наша текущая подписка SAML SSO?"),
    ("alice", "На Team история файла 30 дней или 30 версий?"),
    ("boris", "Сейчас вход в нашей организации работает?"),
    ("alice", "Какой лимит запросов API на тарифе Business при 429?"),
    ("alice", "Нужен ли root для работы NimbusDesk на Linux?"),
]


async def _run_one(
    client: httpx.AsyncClient,
    agent_url: str,
    user_id: str,
    token: str,
    dialog_id: str,
    message: str,
    idx: int,
    is_warmup: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    req_id = None
    ttft_ms = None
    status = "error"
    error = None

    try:
        async with client.stream(
            "POST",
            f"{agent_url}/v1/chat/stream",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json={"dialog_id": dialog_id, "message": message},
        ) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                return {
                    "idx": idx,
                    "warmup": is_warmup,
                    "user_id": user_id,
                    "dialog_id": dialog_id,
                    "request_id": None,
                    "status": "http_error",
                    "http_status": resp.status_code,
                    "ttft_ms": None,
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "error": body[:300],
                }
            cur_ev = "message"
            async for raw in resp.aiter_lines():
                line = raw.strip()
                if not line:
                    continue
                if line.startswith("event: "):
                    cur_ev = line[7:].strip()
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    if cur_ev == "start":
                        req_id = data.get("request_id")
                    elif cur_ev == "text" and data.get("delta") and ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    elif cur_ev == "error":
                        error = data.get("message")
                    elif cur_ev == "finish":
                        status = data.get("status", "completed")
                        if data.get("ttft_ms") is not None:
                            ttft_ms = data["ttft_ms"]
    except Exception as exc:
        error = str(exc)
        status = "exception"

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "idx": idx,
        "warmup": is_warmup,
        "user_id": user_id,
        "dialog_id": dialog_id,
        "request_id": req_id,
        "status": status,
        "http_status": 200,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "error": error,
    }


async def run_load_test(preset: str, concurrency: int, n_requests: int, warmup: int) -> Path:
    settings = get_settings()
    agent_url = settings.agent_api_url
    admin_hdr = {"X-Admin-Token": settings.internal_admin_token}
    version_meta = get_version_metadata(TOOLS_SCHEMA_HASH)
    version_meta["config_preset"] = preset

    results_dir = ROOT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = results_dir / f"load_{preset}_c{concurrency}_{ts}.jsonl"
    latest_path = results_dir / f"load_{preset}_c{concurrency}_latest.jsonl"

    async with httpx.AsyncClient(timeout=90.0) as client:
        await client.post(f"{agent_url}/v1/_admin/reset-agent", headers=admin_hdr)

        for w in range(warmup):
            uid, msg = MIXED_WORKLOAD[w % len(MIXED_WORKLOAD)]
            await _run_one(
                client,
                agent_url,
                uid,
                settings.user_tokens[uid],
                f"load-warm-{concurrency}-{w}",
                msg,
                w,
                is_warmup=True,
            )

        sem = asyncio.Semaphore(concurrency)

        async def _bounded(i: int) -> dict[str, Any]:
            uid, msg = MIXED_WORKLOAD[i % len(MIXED_WORKLOAD)]
            async with sem:
                res = await _run_one(
                    client,
                    agent_url,
                    uid,
                    settings.user_tokens[uid],
                    f"load-c{concurrency}-{i}",
                    msg,
                    i,
                    is_warmup=False,
                )
                res["concurrency"] = concurrency
                res["preset"] = preset
                res["version"] = version_meta
                return res

        measured = await asyncio.gather(*(_bounded(i) for i in range(n_requests)))

    lines = "\n".join(json.dumps(r, ensure_ascii=False) for r in measured) + "\n"
    out_path.write_text(lines, encoding="utf-8")
    latest_path.write_text(lines, encoding="utf-8")

    ok_rows = [r for r in measured if r["status"] == "completed"]
    ttfts = sorted(r["ttft_ms"] for r in ok_rows if r["ttft_ms"] is not None)
    totals = sorted(r["total_ms"] for r in ok_rows)
    med_ttft = ttfts[len(ttfts) // 2] if ttfts else None
    med_tot = totals[len(totals) // 2] if totals else None
    err_rate = round((len(measured) - len(ok_rows)) / max(1, len(measured)), 4)
    print(
        f"[load preset={preset} c={concurrency} n={n_requests}] "
        f"ok={len(ok_rows)}/{len(measured)} err_rate={err_rate} "
        f"median_ttft_ms={med_ttft} median_total_ms={med_tot} -> {out_path}"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run concurrent SSE load test")
    parser.add_argument("--preset", default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    preset = args.preset or get_settings().config_preset
    asyncio.run(run_load_test(preset, args.concurrency, args.requests, args.warmup))


if __name__ == "__main__":
    main()
