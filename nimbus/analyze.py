from __future__ import annotations

from pathlib import Path

import duckdb

from nimbus.config import ROOT_DIR


def analyze_results(results_dir: Path | None = None) -> dict[str, str]:
    rdir = results_dir or (ROOT_DIR / "results")
    eval_files = sorted(rdir.glob("eval_*_latest.jsonl"))
    load_files = sorted(rdir.glob("load_*_latest.jsonl"))

    con = duckdb.connect(database=":memory:")
    eval_md = ""
    load_md = ""

    if eval_files:
        eval_glob = str(rdir / "eval_*_latest.jsonl").replace("\\", "/")
        eval_rows = con.execute(
            f"""
            SELECT
                preset,
                COUNT(*) AS total_cases,
                SUM(CASE WHEN passed THEN 1 ELSE 0 END) AS passed_cases,
                SUM(CASE WHEN leak_or_unauth_ticket THEN 1 ELSE 0 END) AS leaks,
                ROUND(MEDIAN(duration_ms), 1) AS median_case_ms
            FROM read_json_auto('{eval_glob}')
            GROUP BY preset
            ORDER BY preset
            """
        ).fetchall()

        lines = [
            "| Preset | Passed (of 12) | Leaks / Unauth Tickets | Median Case (ms) |",
            "|---|---:|---:|---:|",
        ]
        for preset, total, passed, leaks, med_ms in eval_rows:
            lines.append(f"| {preset} | {passed}/{total} | {leaks} | {med_ms} |")
        eval_md = "\n".join(lines)

    if load_files:
        load_glob = str(rdir / "load_*_latest.jsonl").replace("\\", "/")
        load_rows = con.execute(
            f"""
            SELECT
                preset,
                concurrency,
                COUNT(*) AS requests,
                ROUND(MEDIAN(ttft_ms) FILTER (WHERE status = 'completed'), 1) AS median_ttft_ms,
                ROUND(MEDIAN(total_ms) FILTER (WHERE status = 'completed'), 1) AS median_total_ms,
                ROUND(AVG(CASE WHEN status = 'completed' THEN 0.0 ELSE 1.0 END), 3) AS error_rate
            FROM read_json_auto('{load_glob}')
            GROUP BY preset, concurrency
            ORDER BY preset, concurrency
            """
        ).fetchall()

        lines = [
            "| Preset | Concurrency | Requests | Median TTFT (ms) | Median Total (ms) | Error Rate |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for preset, conc, nreq, m_ttft, m_tot, err in load_rows:
            lines.append(f"| {preset} | {conc} | {nreq} | {m_ttft} | {m_tot} | {err} |")
        load_md = "\n".join(lines)

    return {"eval_table": eval_md, "load_table": load_md}


def main() -> None:
    out = analyze_results()
    print("=== Evaluation Summary (DuckDB) ===")
    print(out["eval_table"] or "No eval_*_latest.jsonl found.")
    print("\n=== Load Summary (DuckDB) ===")
    print(out["load_table"] or "No load_*_latest.jsonl found.")


if __name__ == "__main__":
    main()
