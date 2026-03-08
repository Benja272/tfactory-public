---
name: tfactory-validation
description: >
  5-layer validation pipeline: orchestrator usage, layer config instantiation,
  run_layer/run_all_layers patterns, BaseValidationLayer subclass template.
  Trigger: When running or configuring the validation pipeline.
license: MIT
metadata:
  author: tfactory
  version: "1.0"
  scope:
    - root
  auto_invoke:
    - "Running or configuring validation layers"
---

## When to Use

- Setting up and running the ValidationOrchestrator
- Configuring individual validation layer parameters
- Creating a new validation layer
- Working with ComprehensiveResults

---

## Orchestrator Setup

```python
from src.preprocessing import OHLCData
from src.core.validation import ValidationOrchestrator
from src.core.optimization import StrategyOptimizer
from src.core.strategies import MovingAverageCrossStrategy

orchestrator = ValidationOrchestrator(
    data=ohlc_data,
    strategy_class=MovingAverageCrossStrategy,
    optimizer=optimizer,
    enable_persistent_cache=True,
    random_state=42
)

# REQUIRED before running any layer
orchestrator.configure_data_boundaries(
    insample_ratio=0.60,
    oos_start_ratio=0.60
)

# Optional: phase reports
orchestrator.configure_phase_reports(
    enable=True,
    output_dir=Path("reports/"),
    strategy_name="MyStrategy"
)
```

---

## Running Individual Layers

```python
from src.core.validation.base.config_classes import (
    OptimizationLayerConfig, PermutationLayerConfig,
    WalkForwardLayerConfig, WFPermutationLayerConfig,
    PositionSizingLayerConfig, MonkeyTestLayerConfig, WindowType
)
from src.preprocessing import MetricType

# Layer 1: In-sample optimization
opt_result = orchestrator.run_layer(1, config=OptimizationLayerConfig(
    metric=MetricType.SHARPE_RATIO
))

# Layer 2: Permutation test (auto-runs Layer 1 if needed)
perm_result = orchestrator.run_layer(2, config=PermutationLayerConfig(
    n_permutations=1000, alpha=0.05
))

# Layer 3: Walk-forward testing
wf_result = orchestrator.run_layer(3, config=WalkForwardLayerConfig(
    train_size=150, step_size=80,
    window_type=WindowType.INCREMENTAL,
    dynamic_stepping=True, metric=MetricType.ROMAD
))

# Layer 4: WF permutation (auto-runs Layers 1, 3)
wf_perm = orchestrator.run_layer(4, config=WFPermutationLayerConfig(
    n_permutations=1000, alpha=0.05
))

# Layer 5: Position sizing (auto-runs Layers 1, 3)
ps_result = orchestrator.run_layer(5, config=PositionSizingLayerConfig(
    min_trades_for_sizing=30, n_clusters=10,
    max_dd_threshold=0.15, f_bounds=(0.01, 1.0),
    optimization_method='genetic'
))

# Layer 6: Monkey test (optional)
monkey = orchestrator.run_layer(6, config=MonkeyTestLayerConfig(
    n_monkey_strategies=1000, sampling_method='quasi_monte_carlo'
))
```

---

## Running Multiple Layers

```python
# Specific layers
results = orchestrator.run_layers([3, 4, 5])

# Comprehensive (all layers)
comprehensive = orchestrator.run_comprehensive(
    include_monkey_test=True,
    interactive=False,
    progressive_reporting=True,
    progressive_report_path="reports/progressive.html"
)
# Returns ComprehensiveResults with .robustness_rating ('PASS'/'FAIL'/'MIXED')
```

---

## Creating a New Validation Layer

```python
# 1. Add config in src/core/validation/base/config_classes.py
@dataclass
class MyLayerConfig:
    param_a: int = 100
    alpha: float = 0.05
    enable_cache: bool = True

# 2. Create layer in src/core/validation/layers/my_layer.py
from src.core.validation.base.layer_base import BaseValidationLayer
from src.core.validation.base.execution_context import LayerExecutionContext

class MyLayer(BaseValidationLayer):
    layer_name = "My Custom Layer"

    def execute(self, context: LayerExecutionContext, config=None, **kwargs):
        opt_result = context.memory_cache.get('layer_1_optimization')
        result = self._run_validation(context.data, opt_result, config)
        return result

    def _estimate_computation_time(self) -> float:
        return 60.0

# 3. Register in orchestrator.py:
#    - LAYER_DEPENDENCIES dict
#    - _initialize_layers()
#    - _get_cache_key()
#    - _get_layer_config_class()
```

---

## Cache Keys

| Layer | Key |
|-------|-----|
| 1 | `layer_1_optimization` |
| 2 | `phase_2_permutation` |
| 3 | `layer_3_walk_forward` |
| 4 | `phase_4_wf_permutation` |
| 5 | `phase_5_position_sizing` |
| 6 | `monkey_test` |
