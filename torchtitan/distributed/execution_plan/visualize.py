# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Execution plan timeline, unified memory pool envelope, and Chrome Trace visualizer.

Purpose and Design Rationale
----------------------------
Generates self-contained diagnostic artifacts from any verified ``CompiledPlan`` dict:
1. ``export_chrome_trace(compiled_plan, out_path)``: Emits a standard Perfetto /
   ``chrome://tracing`` JSON trace showing per-device Compute, P2P Forward/Backward,
   Collective, Host D2H/H2D, and CUDA Graph segments with exact timestamps.
2. ``render_plan_report_html(compiled_plan, out_path)``: Renders a zero-dependency
   standalone HTML diagnostic dashboard with interactive SVG Gantt timeline, per-device
   5-component unified memory pool bar chart, bubble fraction, and CVaR_95 tail metrics.

Public API Overview
-------------------
- ``export_chrome_trace(compiled_plan, out_path)``: Write Perfetto/Chrome Trace JSON.
- ``render_plan_report_html(compiled_plan, out_path)``: Write standalone HTML report.

Example
-------
>>> from pathlib import Path
>>> from torchtitan.distributed.execution_plan.visualize import export_chrome_trace
>>> callable(export_chrome_trace)
True
"""

import html
import json
from pathlib import Path
from typing import Any


def _op_label(op: dict[str, Any]) -> tuple[str, str]:
    kind = op["kind"]
    if "ExecUnit" in kind:
        eu = kind["ExecUnit"]
        tag = "Recomp" if eu.get("is_recompute") else "Unit"
        return f"{tag} u{eu['unit_id']} mb{eu['microbatch']}", "compute"
    if "Comm" in kind:
        cm = kind["Comm"]
        return f"{cm['kind']} ({cm['nbytes'] // 1024}KB)", "comm"
    return "GlobalBarrier", "barrier"


def export_chrome_trace(compiled_plan: dict[str, Any], out_path: str | Path) -> Path:
    """Export `compiled_plan['timeline']` into Perfetto / `chrome://tracing` JSON format."""
    events: list[dict[str, Any]] = []
    for op in compiled_plan.get("timeline", []):
        name, cat = _op_label(op)
        start_us = float(op.get("start_us", 0.0))
        end_us = float(op.get("end_us", start_us))
        dur_us = max(0.1, end_us - start_us)
        engine = str(op.get("engine", "Compute"))
        for dev in op.get("devices", [0]):
            events.append(
                {
                    "name": name,
                    "cat": cat,
                    "ph": "X",
                    "ts": start_us,
                    "dur": dur_us,
                    "pid": int(dev),
                    "tid": engine,
                    "args": {"op_id": op.get("op_id"), "deps": op.get("deps", [])},
                }
            )
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"traceEvents": events}, indent=2), encoding="utf-8")
    return dest


def render_plan_report_html(compiled_plan: dict[str, Any], out_path: str | Path) -> Path:
    """Render a standalone HTML diagnostic report (timeline SVG + unified memory breakdown)."""
    metrics = compiled_plan.get("metrics", {})
    plan = compiled_plan.get("plan", {})
    timeline = compiled_plan.get("timeline", [])
    max_us = max((float(op.get("end_us", 1.0)) for op in timeline), default=1.0)
    devs = sorted({int(d) for op in timeline for d in op.get("devices", [0])}) or [0]

    width = 1100
    row_h = 28
    svg_h = max(120, len(devs) * (row_h + 8) + 40)
    color_map = {
        "Compute": "#2563eb",
        "P2pForwardChannel": "#16a34a",
        "P2pBackwardChannel": "#059669",
        "Collective": "#d97706",
        "HostD2h": "#9333ea",
        "HostH2d": "#a855f7",
        "CpuCompute": "#64748b",
    }

    rects: list[str] = []
    for row_idx, dev in enumerate(devs):
        y = 20 + row_idx * (row_h + 8)
        rects.append(
            f'<text x="8" y="{y + 18}" font-size="12" fill="#e2e8f0">GPU {dev}</text>'
        )
    dev_to_row = {d: i for i, d in enumerate(devs)}
    for op in timeline:
        name, _ = _op_label(op)
        s = float(op.get("start_us", 0.0))
        e = float(op.get("end_us", s))
        x = 70.0 + (s / max_us) * (width - 90.0)
        w = max(2.0, ((e - s) / max_us) * (width - 90.0))
        eng = str(op.get("engine", "Compute"))
        fill = color_map.get(eng, "#475569")
        for dev in op.get("devices", [0]):
            y = 20 + dev_to_row[int(dev)] * (row_h + 8)
            tip = html.escape(f"{name} [{eng}] {s:.1f}-{e:.1f} us")
            rects.append(
                f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{row_h - 4}" '
                f'rx="3" fill="{fill}" opacity="0.88"><title>{tip}</title></rect>'
            )

    pool_rows: list[str] = []
    for idx, brk in enumerate(metrics.get("per_device_peak_breakdown", [])):
        tot_gb = (
            int(brk.get("static_state_bytes", 0))
            + int(brk.get("activation_bytes", 0))
            + int(brk.get("grad_bytes", 0))
            + int(brk.get("comm_buffer_bytes", 0))
            + int(brk.get("scoped_dynamic_workspace_bytes", 0))
        ) / (1024**3)
        pool_rows.append(
            f"<tr><td>GPU {idx}</td>"
            f"<td>{brk.get('static_state_bytes', 0) / (1024**3):.2f} GB</td>"
            f"<td>{brk.get('activation_bytes', 0) / (1024**3):.2f} GB</td>"
            f"<td>{brk.get('grad_bytes', 0) / (1024**3):.2f} GB</td>"
            f"<td>{brk.get('comm_buffer_bytes', 0) / (1024**3):.2f} GB</td>"
            f"<td>{brk.get('scoped_dynamic_workspace_bytes', 0) / (1024**3):.2f} GB</td>"
            f"<td><b>{tot_gb:.2f} GB</b></td></tr>"
        )

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Execution Plan Report - {html.escape(str(plan.get("seed_name", "plan")))}</title>
<style>
body {{ font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; margin: 24px; }}
.card {{ background: #1e293b; border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
th, td {{ border-bottom: 1px solid #334155; padding: 6px 10px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
</style></head><body>
<h1>Execution Plan Diagnostic Report</h1>
<div class="card">
  <b>Seed:</b> {html.escape(str(plan.get("seed_name", "unknown")))} &nbsp;|&nbsp;
  <b>Fingerprint:</b> {html.escape(str(compiled_plan.get("fingerprint", "")))} &nbsp;|&nbsp;
  <b>Expected Step:</b> {float(metrics.get("expected_step_us", 0.0)) / 1000.0:.2f} ms &nbsp;|&nbsp;
  <b>CVaR_95:</b> {float(metrics.get("cvar95_step_us", 0.0)) / 1000.0:.2f} ms &nbsp;|&nbsp;
  <b>Bubble:</b> {float(metrics.get("bottleneck", {}).get("bubble_fraction", 0.0)) * 100.0:.1f}%
</div>
<div class="card">
  <h3>Multi-Engine Timeline ({max_us / 1000.0:.2f} ms total)</h3>
  <svg width="{width}" height="{svg_h}" style="background:#020617;border-radius:6px">
    {"".join(rects)}
  </svg>
</div>
<div class="card">
  <h3>Unified Lifetime-Scoped Pool Peak Memory Breakdown</h3>
  <table>
    <tr><th>Device</th><th>Static State</th><th>Activations</th><th>Gradients</th><th>Comm</th><th>Scoped Dynamic</th><th>Total Peak</th></tr>
    {"".join(pool_rows)}
  </table>
</div>
</body></html>
"""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(doc, encoding="utf-8")
    return dest
