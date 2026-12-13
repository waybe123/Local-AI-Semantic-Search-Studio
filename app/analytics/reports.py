"""Report generator for CSV, JSON, Markdown, and Emerald-themed HTML exports."""

from __future__ import annotations

import csv
import html
import io
import json
import time
from pathlib import Path
from typing import Any, Literal

from app.config import get_exports_dir


def _redact_obj(obj: Any, redact_paths: bool) -> Any:
    if not redact_paths:
        return obj
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in {"file_path", "source_path", "thumbnail_path"} and isinstance(v, str) and v:
                out[k] = f"[REDACTED]/{Path(v).name}"
            else:
                out[k] = _redact_obj(v, redact_paths)
        return out
    if isinstance(obj, list):
        return [_redact_obj(x, redact_paths) for x in obj]
    return obj


def export_report(
    report_kind: str,
    title: str,
    payload: dict[str, Any],
    fmt: Literal["json", "csv", "markdown", "html"],
    redact_paths: bool = False,
) -> dict[str, Any]:
    """Generate and persist an export file under data/exports/ and return path & content."""
    clean_payload = _redact_obj(payload, redact_paths=redact_paths)
    ts = time.strftime("%Y%m%d_%H%M%S")
    safe_kind = "".join(c for c in report_kind if c.isalnum() or c in ("-", "_")) or "report"
    ext_map = {"json": "json", "csv": "csv", "markdown": "md", "html": "html"}
    out_path = get_exports_dir() / f"{safe_kind}_{ts}.{ext_map[fmt]}"

    if fmt == "json":
        content = json.dumps(
            {
                "title": title,
                "report_kind": report_kind,
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "paths_redacted": redact_paths,
                "data": clean_payload,
            },
            indent=2,
            ensure_ascii=False,
        )
    elif fmt == "csv":
        content = _to_csv(clean_payload)
    elif fmt == "markdown":
        content = _to_markdown(title, report_kind, clean_payload, redact_paths)
    else:
        content = _to_html(title, report_kind, clean_payload, redact_paths)

    out_path.write_text(content, encoding="utf-8")
    return {
        "file_name": out_path.name,
        "file_path": str(out_path),
        "format": fmt,
        "size_bytes": out_path.stat().st_size,
        "content": content,
    }


def _extract_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("results", "per_query", "collections", "items", "exact_groups", "perceptual_groups"):
        val = payload.get(key)
        if isinstance(val, list) and val:
            flat: list[dict[str, Any]] = []
            for entry in val:
                if isinstance(entry, dict):
                    row = {
                        k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
                        for k, v in entry.items()
                    }
                    flat.append(row)
            if flat:
                return flat
    return [{k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in payload.items()}]


def _to_csv(payload: dict[str, Any]) -> str:
    rows = _extract_rows(payload)
    if not rows:
        return ""
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
    return buf.getvalue()


def _to_markdown(title: str, kind: str, payload: dict[str, Any], redacted: bool) -> str:
    lines = [
        f"# {title}",
        "",
        f"- **Report Type:** `{kind}`",
        f"- **Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Paths Redacted:** {'Yes' if redacted else 'No'}",
        "",
        "## Summary Data",
        "",
        "```json",
        json.dumps(payload, indent=2, ensure_ascii=False)[:12000],
        "```",
    ]
    rows = _extract_rows(payload)
    if rows and len(rows[0]) <= 10:
        headers = list(rows[0].keys())
        lines.extend(["", "## Table View", "", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"])
        for r in rows[:100]:
            vals = [str(r.get(h, "")).replace("\n", " ")[:120] for h in headers]
            lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _to_html(title: str, kind: str, payload: dict[str, Any], redacted: bool) -> str:
    rows = _extract_rows(payload)
    headers = list(rows[0].keys()) if rows else []
    table_head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    table_rows = ""
    for r in rows[:200]:
        cells = "".join(f"<td>{html.escape(str(r.get(h, ''))[:180])}</td>" for h in headers)
        table_rows += f"<tr>{cells}</tr>"

    pretty_json = html.escape(json.dumps(payload, indent=2, ensure_ascii=False)[:20000])
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(title)} — Local AI Semantic Search Studio</title>
<style>
  :root {{
    --bg: #0D1410;
    --surface: #15221A;
    --elevated: #1C3023;
    --border: #294536;
    --accent: #22C55E;
    --accent-soft: #4ADE80;
    --text: #F0FDF4;
    --muted: #A7B8AC;
  }}
  body {{ background: var(--bg); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif; margin: 0; padding: 32px; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  .header {{ background: var(--surface); border: 1px solid var(--border); border-left: 4px solid var(--accent); padding: 20px 24px; border-radius: 12px; margin-bottom: 24px; }}
  h1 {{ margin: 0 0 8px 0; font-size: 22px; color: var(--text); }}
  .meta {{ color: var(--muted); font-size: 13px; }}
  .badge {{ display: inline-block; background: var(--elevated); color: var(--accent-soft); border: 1px solid var(--border); padding: 3px 10px; border-radius: 999px; font-size: 12px; margin-right: 8px; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; margin-bottom: 24px; font-size: 13px; }}
  th {{ background: var(--elevated); color: var(--accent-soft); text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }}
  td {{ padding: 9px 12px; border-bottom: 1px solid var(--border); color: var(--text); word-break: break-word; }}
  pre {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px; overflow-x: auto; font-size: 12px; color: var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>{html.escape(title)}</h1>
    <div class="meta">
      <span class="badge">Local AI Semantic Search Studio</span>
      <span class="badge">Type: {html.escape(kind)}</span>
      <span class="badge">Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}</span>
      <span class="badge">Paths Redacted: {'Yes' if redacted else 'No'}</span>
    </div>
  </div>
  <table><thead><tr>{table_head}</tr></thead><tbody>{table_rows}</tbody></table>
  <h3>Raw JSON Payload</h3>
  <pre>{pretty_json}</pre>
</div>
</body>
</html>
"""
