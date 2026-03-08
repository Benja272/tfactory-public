# Validation Framework

> For code examples and orchestrator usage patterns, invoke: `tfactory-validation`.

---

## Rules

### ALWAYS
- Subclass `BaseValidationLayer` for new layers
- Use `LayerExecutionContext` for shared state between layers
- Call `configure_data_boundaries()` before running any layer
- Respect the layer dependency graph (below)
- Register new layers in `orchestrator.py`: `LAYER_DEPENDENCIES`, `_initialize_layers()`, `_get_cache_key()`, `_get_layer_config_class()`

### NEVER
- Access other layers' results directly — use `context.memory_cache`
- Force caching — use the `enable_persistent_cache` parameter
- Skip `configure_data_boundaries()` — layers will fail without data splits
- Break the dependency chain — layers auto-run their prerequisites

---

## Layer Dependency Graph

```
Layer 1 (Optimization) ── no dependencies
Layer 2 (Permutation) ──> Layer 1
Layer 3 (Walk-Forward) ── no dependencies
Layer 4 (WF Permutation) ──> Layer 1, Layer 3
Layer 5 (Position Sizing) ──> Layer 1, Layer 3
Layer 6 (Monkey Test) ── no dependencies (optional)
```

---

## Decision Tree

### Creating a new validation layer
1. Add config dataclass in `base/config_classes.py`
2. Create layer class in `layers/{name}_layer.py`, subclassing `BaseValidationLayer`
3. Implement `execute(context, config, **kwargs)` and `_estimate_computation_time()`
4. Register in `orchestrator.py` (4 locations: dependencies, init, cache key, config class)

---

## Naming

| Entity | Pattern | Example |
|--------|---------|---------|
| Layer class | `{Concept}Layer` | `PermutationLayer` |
| Config class | `{Concept}LayerConfig` | `PermutationLayerConfig` |
| Cache key | `layer_{n}_{concept}` or `phase_{n}_{concept}` | `layer_1_optimization` |

---

## QA Checklist

- [ ] Layer dependencies declared in `LAYER_DEPENDENCIES`
- [ ] Config dataclass has sensible defaults
- [ ] `_estimate_computation_time()` returns realistic seconds
- [ ] Layer reads prerequisites from `context.memory_cache`, not directly
