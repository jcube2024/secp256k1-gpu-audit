#!/usr/bin/env python3
"""
html_report.py — Self-Contained Offline HTML Dashboard Generator for secp256k1 Batch Audits.
Zero external dependencies. Produces a standalone interactive HTML report for `auto_pipeline.py`.
"""

import html
import math
import os
import time
from typing import Dict, List


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def _svg_donut(solved: int, suspects: int, clean: int) -> str:
    total = max(1, solved + suspects + clean)
    r = 54.0
    circ = 2.0 * math.pi * r
    segs = [(solved, "#ef4444"), (suspects, "#f59e0b"), (clean, "#10b981")]
    offset = 0.0
    circles = []
    for cnt, color in segs:
        if cnt <= 0:
            continue
        length = (cnt / float(total)) * circ
        circles.append(
            f'<circle cx="70" cy="70" r="{r:.1f}" fill="none" stroke="{color}" '
            f'stroke-width="18" stroke-dasharray="{length:.2f} {circ - length:.2f}" '
            f'stroke-dashoffset="{-offset:.2f}" transform="rotate(-90 70 70)"/>'
        )
        offset += length
    return (
        '<svg viewBox="0 0 140 140" width="140" height="140">'
        '<circle cx="70" cy="70" r="54.0" fill="none" stroke="#1e293b" stroke-width="18"/>'
        + "".join(circles)
        + f'<text x="70" y="67" text-anchor="middle" fill="#f8fafc" font-size="22" font-weight="700">{total}</text>'
        + '<text x="70" y="84" text-anchor="middle" fill="#94a3b8" font-size="11">files</text></svg>'
    )


def generate_html_report(
    out_html_path: str,
    state: Dict,
    file_cache: Dict[str, Dict],
    elapsed_s: float = 0.0,
    title: str = "secp256k1 Zero-Knowledge GPU Audit Report",
) -> str:
    solved_map = state.get("solved", {})
    suspect_map = state.get("suspects", {})
    all_files = sorted(set(file_cache.keys()) | set(solved_map.keys()) | set(suspect_map.keys()))
    n_total = len(all_files)
    n_solved = sum(1 for fp in all_files if fp in solved_map)
    n_suspect = sum(1 for fp in all_files if fp not in solved_map and fp in suspect_map)
    n_clean = max(0, n_total - n_solved - n_suspect)
    total_sigs = sum(file_cache[fp]["count"] for fp in all_files if fp in file_cache)

    rows_html: List[str] = []
    for fp in all_files:
        bn = os.path.basename(fp)
        cnt = file_cache[fp]["count"] if fp in file_cache else 0
        if fp in solved_map:
            inf = solved_map[fp]
            st_cls, st_txt = "vuln", "VULNERABLE"
            details = f'<div><b>Method:</b> {_esc(inf.get("method", "RECOVERED"))}</div><div class="mono"><b>PubKey:</b> {_esc(str(inf.get("pubkey", ""))[:34])}...</div>'
        elif fp in suspect_map:
            st_cls, st_txt = "susp", "SUSPECT"
            details = f'<div>{_esc(suspect_map[fp])}</div>'
        else:
            st_cls, st_txt = "clean", "CLEAN"
            details = '<div class="muted">Passed all algebraic, topological, BDD &amp; GPU X-Ray checks</div>'
        rows_html.append(f'<tr data-status="{st_cls}"><td><span class="badge {st_cls}">{st_txt}</span></td><td class="mono">{_esc(bn)}</td><td class="num">{cnt:,}</td><td>{details}</td></tr>')

    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(title)}</title>
<style>
:root{{--bg:#0b1120;--card:#111827;--border:#1f2937;--text:#f8fafc;--muted:#94a3b8;--red:#ef4444;--amber:#f59e0b;--green:#10b981;--blue:#38bdf8;}}
*{{box-sizing:border-box;}}body{{margin:0;font-family:ui-sans-serif,system-ui,sans-serif;background:var(--bg);color:var(--text);padding:24px;}}
.wrap{{max-width:1220px;margin:0 auto;}}header{{border-bottom:1px solid var(--border);padding-bottom:14px;margin-bottom:20px;}}
h1{{margin:0;font-size:24px;}}.sub{{color:var(--muted);font-size:13px;margin-top:4px;}}
.summary-row{{display:flex;gap:18px;align-items:center;flex-wrap:wrap;margin-bottom:20px;}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;flex:1;}}
.card{{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:16px;}}
.kpi-lbl{{color:var(--muted);font-size:12px;text-transform:uppercase;}}.kpi-val{{font-size:28px;font-weight:700;margin-top:6px;}}
.c-red{{color:var(--red);}}.c-amber{{color:var(--amber);}}.c-green{{color:var(--green);}}.c-blue{{color:var(--blue);}}
.toolbar{{display:flex;gap:10px;margin-bottom:14px;flex-wrap:wrap;}}
input[type=search]{{background:#0f172a;border:1px solid var(--border);color:var(--text);padding:8px 12px;border-radius:8px;min-width:260px;}}
button.flt{{background:#1e293b;border:1px solid var(--border);color:var(--text);padding:7px 14px;border-radius:8px;cursor:pointer;}}
button.flt.active{{border-color:var(--blue);color:var(--blue);}}
table{{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--border);border-radius:12px;overflow:hidden;}}
th,td{{text-align:left;padding:12px 14px;border-bottom:1px solid var(--border);font-size:13px;vertical-align:top;}}
th{{background:#0f172a;color:var(--muted);font-size:11px;text-transform:uppercase;}}
.mono{{font-family:ui-monospace,Consolas,monospace;font-size:12px;word-break:break-all;}}.num{{text-align:right;}}
.badge{{display:inline-block;padding:3px 9px;border-radius:999px;font-size:11px;font-weight:700;}}
.badge.vuln{{background:rgba(239,68,68,.16);color:#fca5a5;border:1px solid rgba(239,68,68,.4);}}
.badge.susp{{background:rgba(245,158,11,.16);color:#fcd34d;border:1px solid rgba(245,158,11,.4);}}
.badge.clean{{background:rgba(16,185,129,.16);color:#6ee7b7;border:1px solid rgba(16,185,129,.4);}}
.muted{{color:var(--muted);}}
</style></head><body><div class="wrap">
<header><h1>{_esc(title)}</h1><div class="sub">Generated: {_esc(ts)} &bull; Runtime: {elapsed_s:.2f}s &bull; Engine: secp256k1-gpu-audit (Albrecht-Heninger BDD + Cantor-Zassenhaus + GPU X-Ray)</div></header>
<div class="summary-row">
  <div class="card" style="display:flex;align-items:center;gap:18px;">{_svg_donut(n_solved, n_suspect, n_clean)}<div style="font-size:13px;"><div><span class="c-red">&#9679;</span> Vulnerable: <b>{n_solved}</b></div><div><span class="c-amber">&#9679;</span> Suspect: <b>{n_suspect}</b></div><div><span class="c-green">&#9679;</span> Clean: <b>{n_clean}</b></div></div></div>
  <div class="grid"><div class="card"><div class="kpi-lbl">Files</div><div class="kpi-val c-blue">{n_total}</div></div><div class="card"><div class="kpi-lbl">Signatures</div><div class="kpi-val">{total_sigs:,}</div></div><div class="card"><div class="kpi-lbl">Recovered</div><div class="kpi-val c-red">{n_solved}</div></div><div class="card"><div class="kpi-lbl">Suspects</div><div class="kpi-val c-amber">{n_suspect}</div></div></div>
</div>
<div class="toolbar"><input id="q" type="search" placeholder="Filter..." oninput="fR()"><button class="flt active" onclick="sF('all',this)">All ({n_total})</button><button class="flt" onclick="sF('vuln',this)">Vulnerable ({n_solved})</button><button class="flt" onclick="sF('susp',this)">Suspect ({n_suspect})</button><button class="flt" onclick="sF('clean',this)">Clean ({n_clean})</button></div>
<table><thead><tr><th>Status</th><th>File</th><th class="num">Signatures</th><th>Details</th></tr></thead><tbody id="tb">{''.join(rows_html)}</tbody></table>
</div><script>let cF='all';function sF(f,b){{cF=f;document.querySelectorAll('button.flt').forEach(x=>x.classList.remove('active'));b.classList.add('active');fR();}}function fR(){{const q=document.getElementById('q').value.toLowerCase();document.querySelectorAll('#tb tr').forEach(tr=>{{tr.style.display=(cF==='all'||tr.getAttribute('data-status')===cF)&&(!q||tr.innerText.toLowerCase().includes(q))?'':'none';}});}}</script></body></html>"""
    os.makedirs(os.path.dirname(os.path.abspath(out_html_path)), exist_ok=True)
    with open(out_html_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return os.path.abspath(out_html_path)
