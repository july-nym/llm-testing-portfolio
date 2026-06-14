# Reports

- **`sample_report.html`** — a checked-in, pre-rendered dashboard so you can see
  the output without running anything. Open it in a browser. The numbers are
  illustrative (see the banner in the file), not from a live run.
- **`generate_report.py`** — renders the dashboard from a `results.json`, or from
  built-in sample data if none is present. Stdlib-only, Chart.js from CDN.

## Producing a real report from a run

The suites print machine-readable headline lines (`[accuracy] pass_rate=...`,
`[hallucination] rate=...`, etc.). The lightweight path is to also emit a
JUnit/JSON file from pytest and post-process into `results.json`:

```bash
# fast subset, with the standalone pytest-html artifact
pytest -m "not slow" --html=reports/pytest.html --self-contained-html

# then render the custom dashboard (uses results.json if you produced one,
# otherwise the built-in sample)
python reports/generate_report.py --out reports/report.html
```

`results.json` schema is documented inline in `generate_report.py`
(`SAMPLE_RESULTS`). Wiring the printed metrics into that schema is left as a
small, intentionally-visible integration seam — see the TODO in the CI workflow.
