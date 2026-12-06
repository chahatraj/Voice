#!/usr/bin/env python3
"""Renders a clean, presentable standalone HTML research log from experiments/."""

from __future__ import annotations

import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from voice.paths import resolve_paths


def _md_inline(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
    return escaped


def _simple_md_to_html(md_text: str) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    in_list = False
    in_table = False

    def _close_blocks() -> None:
        nonlocal in_list, in_table
        if in_list:
            out.append("</ul>")
            in_list = False
        if in_table:
            out.append("</tbody></table>")
            in_table = False

    for line in lines:
        s = line.strip()
        if not s:
            _close_blocks()
            continue
        if s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(set(c) <= {"-", ":", " "} for c in cells):
                continue
            if not in_table:
                _close_blocks()
                in_table = True
                header = "".join(f"<th>{_md_inline(c)}</th>" for c in cells)
                out.append(f"<table><thead><tr>{header}</tr></thead><tbody>")
            else:
                row = "".join(f"<td>{_md_inline(c)}</td>" for c in cells)
                out.append(f"<tr>{row}</tr>")
            continue
        if in_table:
            _close_blocks()
        if s.startswith("### "):
            _close_blocks()
            out.append(f"<h3>{_md_inline(s[4:])}</h3>")
        elif s.startswith("## "):
            _close_blocks()
            out.append(f"<h2>{_md_inline(s[3:])}</h2>")
        elif s.startswith("# "):
            _close_blocks()
            out.append(f"<h1>{_md_inline(s[2:])}</h1>")
        elif s.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_md_inline(s[2:])}</li>")
        elif s.startswith("> "):
            _close_blocks()
            out.append(f"<blockquote>{_md_inline(s[2:])}</blockquote>")
        else:
            _close_blocks()
            out.append(f"<p>{_md_inline(s)}</p>")

    _close_blocks()
    return "\n".join(out)


def render_report(repo_root: Path | None = None) -> Path:
    paths = resolve_paths(repo_root)
    exp_dir = paths.experiments_dir

    log_md = (
        (exp_dir / "LOG.md").read_text(encoding="utf-8")
        if (exp_dir / "LOG.md").is_file()
        else ""
    )
    best_md = (
        (exp_dir / "BEST.md").read_text(encoding="utf-8")
        if (exp_dir / "BEST.md").is_file()
        else ""
    )
    target_md = (
        (exp_dir / "TARGET_TABLE.md").read_text(encoding="utf-8")
        if (exp_dir / "TARGET_TABLE.md").is_file()
        else ""
    )

    runs: list[dict[str, object]] = []
    runs_path = exp_dir / "runs.jsonl"
    if runs_path.is_file():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                runs.append(json.loads(line))

    run_rows_html = ""
    for r in reversed(runs):
        badge = (
            "badge-mock"
            if r.get("mock_mode")
            else ("badge-ok" if r.get("status") == "done" else "badge-fail")
        )
        mode_label = (
            "SIMULATED/MOCK" if r.get("mock_mode") else str(r.get("status", "")).upper()
        )
        metrics_str = html.escape(json.dumps(r.get("metrics", {}), sort_keys=True))
        run_rows_html += (
            f"<tr>"
            f"<td><code>{html.escape(str(r.get('run_id', '')))}</code></td>"
            f"<td>{html.escape(str(r.get('recipe', '')))}</td>"
            f"<td><span class='badge {badge}'>{mode_label}</span></td>"
            f"<td><code>{html.escape(str(r.get('git_commit', '')))}</code></td>"
            f"<td>{html.escape(str(r.get('elapsed_s', '')))}s</td>"
            f"<td><code>{metrics_str}</code></td>"
            f"</tr>\n"
        )

    if not run_rows_html:
        run_rows_html = "<tr><td colspan='6'>No runs recorded yet.</td></tr>"

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Voice Research Log — Accent Laundering, APCG, &amp; Voice Agents</title>
<style>
  :root {{
    --ink: #1f2937; --muted: #6b7280; --bg: #ffffff; --surface: #f9fafb;
    --border: #e5e7eb; --accent: #1d4ed8; --ok: #047857; --warn: #b45309; --fail: #b91c1c;
  }}
  body {{ font-family: "Amazon Ember", "Cantarell", -apple-system, BlinkMacSystemFont, sans-serif;
          color: var(--ink); background: var(--bg); max-width: 1080px; margin: 2rem auto; padding: 0 1.5rem; line-height: 1.6; }}
  header {{ border-bottom: 2px solid var(--ink); padding-bottom: 1rem; margin-bottom: 2rem; }}
  header h1 {{ margin: 0 0 0.25rem 0; font-size: 1.9rem; font-weight: 600; }}
  header p {{ margin: 0; color: var(--muted); font-size: 0.95rem; }}
  section {{ margin-bottom: 2.5rem; }}
  h2 {{ font-size: 1.35rem; border-bottom: 1px solid var(--border); padding-bottom: 0.35rem; margin-top: 2rem; }}
  h3 {{ font-size: 1.08rem; color: var(--accent); margin-top: 1.4rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; font-size: 0.9rem; }}
  th, td {{ border: 1px solid var(--border); padding: 0.5rem 0.65rem; text-align: left; vertical-align: top; }}
  th {{ background: var(--surface); font-weight: 600; }}
  code {{ background: #f3f4f6; padding: 0.1rem 0.3rem; border-radius: 3px; font-size: 0.85em; }}
  blockquote {{ border-left: 3px solid var(--warn); background: #fffbeb; padding: 0.6rem 1rem; margin: 1rem 0; color: #78350f; }}
  .badge {{ display: inline-block; padding: 0.15rem 0.45rem; border-radius: 4px; font-size: 0.78rem; font-weight: 600; }}
  .badge-ok {{ background: #d1fae5; color: var(--ok); }}
  .badge-mock {{ background: #fef3c7; color: var(--warn); }}
  .badge-fail {{ background: #fee2e2; color: var(--fail); }}
</style>
</head>
<body>
<header>
  <h1>Voice Open Research Log</h1>
  <p>Accent Laundering, Calibrated APCG Synthesis, &amp; Counterfactual Voice-Agent Evaluation &middot; Generated {now_str}</p>
</header>

<section id="best">
  {_simple_md_to_html(best_md)}
</section>

<section id="targets">
  {_simple_md_to_html(target_md)}
</section>

<section id="runs">
  <h2>Machine-Readable Run Registry (<code>experiments/runs.jsonl</code>)</h2>
  <table>
    <thead><tr><th>Run ID</th><th>Recipe</th><th>Status</th><th>Git SHA</th><th>Time</th><th>Headline Metrics</th></tr></thead>
    <tbody>
      {run_rows_html}
    </tbody>
  </table>
</section>

<section id="timeline">
  {_simple_md_to_html(log_md)}
</section>
</body>
</html>
"""
    out_path = exp_dir / "report.html"
    out_path.write_text(page, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    output = render_report()
    print(f"Rendered research log: {output}")
