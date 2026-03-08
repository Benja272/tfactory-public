# Visualization

> For code examples and templates, invoke: `tfactory-visualization`.

---

## Rules

### ALWAYS
- Create charts via `ChartFactory` static methods
- Return `go.Figure` from all chart creation methods
- Convert log returns to simple returns before charting or passing to templates
- Subclass `BaseGenerator` for new report types
- Use Jinja2 templates in `templates/` extending `base.html`
- Use `serialize_chart(figure)` to embed Plotly charts in templates
- Use the `| safe` filter when rendering serialized charts in templates

### NEVER
- Create charts outside `ChartFactory`
- Write raw HTML directly — use Jinja2 templates
- Pass log returns to chart methods without converting
- Hardcode CSS — use `static/css/trading.css`

---

## Decision Tree

### Adding a new chart type
1. Add a static method to `ChartFactory` in `core/chart_factory.py`
2. Accept a `config` dict for overrides, merge with `DEFAULT_CONFIG`
3. Return `go.Figure`

### Adding a new report type
1. Create generator in `generators/{type}_generator.py`, subclassing `BaseGenerator`
2. Implement `create_report(result_data, output_path) -> Path`
3. Create Jinja2 template in `templates/{type}_report.html` extending `base.html`
4. Use `self.get_default_context()` for metadata, `self.serialize_chart()` for charts

### Adding a new template filter
1. Add to the Jinja2 environment setup in `BaseGenerator`
2. Existing filters: `percentage`, `currency`, `number`

---

## Structure

```
src/visualization/
├── core/           # ChartFactory, export utilities
├── charts/         # Specialized chart modules (metrics, regime, validation)
├── generators/     # Report generators (base, strategy, regime, validation, ...)
│   └── phase_generators/  # Phase-specific report generators
├── templates/      # Jinja2 HTML templates (extend base.html)
│   └── phase_reports/     # Phase-specific templates
└── static/css/     # Shared stylesheets
```

---

## QA Checklist

- [ ] All charts created through `ChartFactory`
- [ ] Log returns converted before display values
- [ ] Template extends `base.html`
- [ ] Charts embedded via `serialize_chart()` + `| safe`
