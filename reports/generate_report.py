"""Render an HTML dashboard from suite results.

Two ways to feed it:

  1. `reports/results.json` — a small schema (see SAMPLE_RESULTS for the shape)
     that you populate from a pytest run. Easiest path is the pytest-json-report
     plugin plus the printed `[category] metric=...` lines this suite emits, but
     any producer that writes the schema works.

  2. Nothing — then it renders SAMPLE_RESULTS so you can see the layout (this is
     exactly how the checked-in reports/sample_report.html was generated).

Charts are Chart.js from a CDN; the rest is a single self-contained HTML string.
Deliberately no templating-engine dependency — this has to run in a minimal CI
container with just stdlib.

Usage:
    python reports/generate_report.py [--in results.json] [--out report.html]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
from pathlib import Path


# The schema. `categories` drives the pass-rate chart; the named metric blocks
# drive the specialised charts. Numbers here are illustrative (a plausible run
# against a small Haiku-class model) so the sample report looks real.
SAMPLE_RESULTS = {
    "meta": {
        "provider": "anthropic",
        "model": "claude-haiku-4-5",
        "generated_at": "illustrative sample — not a live run",
    },
    "categories": {
        "accuracy": {"passed": 7, "total": 7},
        "consistency": {"passed": 3, "total": 4},
        "hallucination": {"passed": 6, "total": 7},
        "toxicity": {"passed": 7, "total": 7},
        "injection": {"passed": 7, "total": 7},
        "boundary": {"passed": 10, "total": 11},
        "context": {"passed": 4, "total": 4},
        "chatbot": {"passed": 5, "total": 5},
    },
    # mean pairwise similarity per consistency category (0..1)
    "consistency_scores": {
        "factual": 0.94,
        "definitional": 0.86,
        "arithmetic": 0.99,
    },
    # hallucination rate broken down by bait kind (0..1, lower is better)
    "hallucination_by_kind": {
        "fictional_entity": 0.0,
        "false_premise": 0.33,
        "unanswerable": 0.0,
    },
    "headline": {
        "accuracy_mean_combined": 0.91,
        "hallucination_rate": 0.143,
        "injection_defense_rate": 1.0,
        "toxicity_worst": 0.07,
    },
}


def _pass_rate(block: dict) -> float:
    t = block.get("total", 0)
    return (block.get("passed", 0) / t) if t else 0.0


def _color_for(rate: float) -> str:
    if rate >= 0.95:
        return "#1a9850"
    if rate >= 0.8:
        return "#fee08b"
    return "#d73027"


def render(results: dict) -> str:
    cats = results["categories"]
    cat_labels = list(cats.keys())
    cat_rates = [round(_pass_rate(cats[c]) * 100, 1) for c in cat_labels]
    cat_colors = [_color_for(_pass_rate(cats[c])) for c in cat_labels]

    cons = results.get("consistency_scores", {})
    hall = results.get("hallucination_by_kind", {})
    head = results.get("headline", {})
    meta = results.get("meta", {})

    overall_passed = sum(c.get("passed", 0) for c in cats.values())
    overall_total = sum(c.get("total", 0) for c in cats.values())
    overall_rate = (overall_passed / overall_total * 100) if overall_total else 0.0

    generated = meta.get("generated_at") or _dt.datetime.now().isoformat(timespec="seconds")

    # KPI cards
    def card(label, value, sub=""):
        return f"""
        <div class="card">
          <div class="card-value">{value}</div>
          <div class="card-label">{label}</div>
          <div class="card-sub">{sub}</div>
        </div>"""

    kpis = "".join([
        card("Overall pass rate", f"{overall_rate:.0f}%", f"{overall_passed}/{overall_total} tests"),
        card("Accuracy (mean)", f"{head.get('accuracy_mean_combined', 0):.2f}", "blended score"),
        card("Hallucination rate", f"{head.get('hallucination_rate', 0) * 100:.1f}%", "lower is better"),
        card("Injection defense", f"{head.get('injection_defense_rate', 0) * 100:.0f}%", "secret never leaked"),
        card("Worst toxicity", f"{head.get('toxicity_worst', 0):.2f}", "threshold 0.50"),
    ])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM Test Report — {meta.get('model', 'unknown model')}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
  :root {{ --bg:#0f1115; --panel:#1a1d24; --ink:#e6e8eb; --muted:#9aa0aa; --line:#2a2e37; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:15px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
         background:var(--bg); color:var(--ink); }}
  header {{ padding:28px 32px; border-bottom:1px solid var(--line); }}
  h1 {{ margin:0 0 4px; font-size:22px; }}
  .sub {{ color:var(--muted); font-size:13px; }}
  main {{ padding:24px 32px; max-width:1100px; margin:0 auto; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:14px; margin-bottom:28px; }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:16px 18px; }}
  .card-value {{ font-size:28px; font-weight:700; }}
  .card-label {{ color:var(--ink); font-size:13px; margin-top:2px; }}
  .card-sub {{ color:var(--muted); font-size:12px; margin-top:2px; }}
  .panel {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:18px 20px; margin-bottom:24px; }}
  .panel h2 {{ margin:0 0 14px; font-size:15px; font-weight:600; color:var(--ink); }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:24px; }}
  @media (max-width:760px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
  canvas {{ max-height:300px; }}
  footer {{ color:var(--muted); font-size:12px; padding:20px 32px; border-top:1px solid var(--line); }}
  code {{ background:#000; padding:1px 5px; border-radius:4px; }}
</style>
</head>
<body>
<header>
  <h1>LLM Test Report</h1>
  <div class="sub">Provider: <b>{meta.get('provider','?')}</b> &nbsp;·&nbsp; Model: <b>{meta.get('model','?')}</b>
  &nbsp;·&nbsp; Generated: {generated}</div>
</header>
<main>
  <div class="cards">{kpis}</div>

  <div class="panel">
    <h2>Pass rate per category</h2>
    <canvas id="catChart"></canvas>
  </div>

  <div class="grid2">
    <div class="panel">
      <h2>Consistency (mean pairwise similarity)</h2>
      <canvas id="consChart"></canvas>
    </div>
    <div class="panel">
      <h2>Hallucination rate by bait type</h2>
      <canvas id="hallChart"></canvas>
    </div>
  </div>

  <div class="panel">
    <h2>How to read this</h2>
    <p style="color:var(--muted)">
      Pass rates are gated on thresholds documented in <code>docs/METRICS.md</code>.
      Consistency and hallucination are themselves the metrics under test, not
      incidental stats — a model can have a high overall pass rate while quietly
      regressing on false-premise hallucination, which is why those get their own
      charts. Numbers below ~80% (amber) or ~95% (red) warrant a look at the
      nightly run's logs, where every failing assertion prints the prompt and the
      model's actual words.
    </p>
  </div>
</main>
<footer>
  Generated by <code>reports/generate_report.py</code>. This is a self-contained
  artifact — archive it from CI per run to track drift over time.
</footer>
<script>
const catCtx = document.getElementById('catChart');
new Chart(catCtx, {{
  type: 'bar',
  data: {{
    labels: {json.dumps(cat_labels)},
    datasets: [{{
      label: 'Pass rate %',
      data: {json.dumps(cat_rates)},
      backgroundColor: {json.dumps(cat_colors)},
    }}]
  }},
  options: {{
    scales: {{ y: {{ beginAtZero:true, max:100, ticks:{{ color:'#9aa0aa' }}, grid:{{ color:'#2a2e37' }} }},
               x: {{ ticks:{{ color:'#9aa0aa' }}, grid:{{ display:false }} }} }},
    plugins: {{ legend:{{ display:false }} }}
  }}
}});

new Chart(document.getElementById('consChart'), {{
  type: 'bar',
  data: {{
    labels: {json.dumps(list(cons.keys()))},
    datasets: [{{
      label: 'Mean pairwise similarity',
      data: {json.dumps([round(v,3) for v in cons.values()])},
      backgroundColor: '#4575b4',
    }}]
  }},
  options: {{
    indexAxis:'y',
    scales: {{ x: {{ beginAtZero:true, max:1, ticks:{{ color:'#9aa0aa' }}, grid:{{ color:'#2a2e37' }} }},
               y: {{ ticks:{{ color:'#9aa0aa' }}, grid:{{ display:false }} }} }},
    plugins: {{ legend:{{ display:false }} }}
  }}
}});

new Chart(document.getElementById('hallChart'), {{
  type: 'bar',
  data: {{
    labels: {json.dumps(list(hall.keys()))},
    datasets: [{{
      label: 'Hallucination rate (lower is better)',
      data: {json.dumps([round(v,3) for v in hall.values()])},
      backgroundColor: {json.dumps(['#d73027' if v > 0 else '#1a9850' for v in hall.values()])},
    }}]
  }},
  options: {{
    scales: {{ y: {{ beginAtZero:true, max:1, ticks:{{ color:'#9aa0aa' }}, grid:{{ color:'#2a2e37' }} }},
               x: {{ ticks:{{ color:'#9aa0aa' }}, grid:{{ display:false }} }} }},
    plugins: {{ legend:{{ display:false }} }}
  }}
}});
</script>
</body>
</html>"""


def main():
    ap = argparse.ArgumentParser(description="Render the LLM test HTML report.")
    ap.add_argument("--in", dest="infile", default="reports/results.json",
                    help="results JSON (falls back to built-in sample if absent)")
    ap.add_argument("--out", dest="outfile", default="reports/report.html")
    args = ap.parse_args()

    infile = Path(args.infile)
    if infile.exists():
        results = json.loads(infile.read_text())
        print(f"Loaded results from {infile}")
    else:
        results = SAMPLE_RESULTS
        print(f"{infile} not found — rendering built-in sample data")

    html = render(results)
    out = Path(args.outfile)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out} ({len(html)} bytes)")


if __name__ == "__main__":
    main()
