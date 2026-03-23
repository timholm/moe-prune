# moe-prune

Evolutionary pruning framework that finds optimal non-uniform layer-wise expert allocations for Sparse Mixture-of-Experts models.

## What it does

Sparse MoE models are memory-bound because the full expert pool must be stored even though most experts are rarely activated. Uniform pruning wastes capacity by treating all layers equally. moe-prune uses ESAP (Expert Speculative Assessment for Pruning), a speculative-decoding-inspired metric that measures routing distribution divergence using only router logits, to cheaply evaluate pruning candidates without autoregressive decoding. An evolutionary algorithm searches over layer-wise allocations to minimize ESAP score while respecting a total sparsity budget.

Based on: https://arxiv.org/abs/2603.06003

## Install

```bash
pip install moe-prune
```

Or clone and use directly:

```bash
git clone https://github.com/timholm/moe-prune.git
cd moe-prune
pip install numpy
```

## Usage

### Run the built-in demo

```bash
python3 moe_prune.py
```

Output:

```
Building synthetic MoE model (8 layers, 8 experts each)...
Total experts: 64

Target sparsity: 50%

Uniform pruning ESAP score: 0.XXXXXX
  Keep counts: [4, 4, 4, 4, 4, 4, 4, 4]
  Actual sparsity: 50.00%

Running evolutionary search...
  Gen   0: best ESAP = ...
  Gen  20: best ESAP = ...
  ...

Evolutionary pruning ESAP score: 0.XXXXXX
  Keep counts: [3, 5, 2, 6, ...]
  Actual sparsity: 50.00%

Improvement over uniform: XX.X%
```

### Use as a library

```python
from moe_prune import (
    build_synthetic_model,
    evolutionary_search,
    EvolutionConfig,
    apply_pruning,
    compute_sparsity,
    esap_score_allocation,
    create_uniform_allocation,
)

# Build or load your MoE model config
model = build_synthetic_model(num_layers=8, experts_per_layer=8)

# Run evolutionary search at 50% sparsity
config = EvolutionConfig(
    population_size=30,
    num_generations=80,
    target_sparsity=0.5,
    seed=42,
)
best = evolutionary_search(model, config)

# Compare against uniform baseline
uniform = create_uniform_allocation(model, target_sparsity=0.5)
uniform_score = esap_score_allocation(model, uniform).score

print(f"Uniform ESAP:      {uniform_score:.6f}")
print(f"Evolutionary ESAP: {best.score:.6f}")
print(f"Keep counts:       {best.allocation.keep_counts}")
print(f"Sparsity:          {compute_sparsity(model, best.allocation):.1%}")

# Get which experts to keep per layer
kept = apply_pruning(model, best.allocation)
for i, experts in enumerate(kept):
    print(f"  Layer {i}: keep experts {experts}")
```

### Integrate with real models (Mixtral, DeepSeek, etc.)

```python
from moe_prune import (
    ExpertInfo, MoELayerConfig, MoEModelConfig,
    evolutionary_search, EvolutionConfig, apply_pruning,
)

# 1. Collect router logits from a calibration pass
# router_logits_per_layer: list of np.ndarray, each shape (num_tokens, num_experts)

layers = []
for idx, logits in enumerate(router_logits_per_layer):
    layers.append(MoELayerConfig(
        layer_idx=idx,
        num_experts=logits.shape[1],
        router_logits=logits,
    ))
model = MoEModelConfig(layers=layers, top_k=2)

# 2. Search for optimal allocation
best = evolutionary_search(model, EvolutionConfig(target_sparsity=0.5, seed=42))

# 3. Get expert indices to retain
kept = apply_pruning(model, best.allocation)
```

## API

### Data structures

- **`ExpertInfo(layer_idx, expert_idx, weight, activation_freq=0.0)`** — Metadata for a single expert. `weight` is a flattened numpy parameter vector, `activation_freq` is how often the expert is routed to.
- **`MoELayerConfig(layer_idx, num_experts, experts=[], router_logits=None)`** — Configuration for one MoE layer. `router_logits` is shape `(num_tokens, num_experts)`.
- **`MoEModelConfig(layers, top_k=2)`** — Full model config. Properties: `num_layers`, `total_experts`.
- **`PruningAllocation(keep_counts)`** — Layer-wise expert keep counts. Properties: `total_kept`. Methods: `experts_pruned(model) -> int`.
- **`ESAPResult(allocation, score, per_layer_scores)`** — Result of ESAP evaluation. `score` is lower-is-better (divergence from full model).
- **`EvolutionConfig(population_size=20, num_generations=50, mutation_rate=0.3, crossover_rate=0.5, elite_count=2, target_sparsity=0.5, seed=None)`** — Evolutionary search hyperparameters.

### Core functions

- **`compute_router_entropy(router_logits) -> np.ndarray`** — Per-token entropy of router distribution. Input shape `(num_tokens, num_experts)`, output shape `(num_tokens,)`.
- **`compute_activation_frequencies(router_logits, top_k) -> np.ndarray`** — How often each expert is activated. Output shape `(num_experts,)`, sums to `top_k`.
- **`rank_experts_in_layer(layer, top_k) -> list[int]`** — Expert indices sorted by decreasing importance.
- **`esap_score_layer(layer, keep_count, top_k) -> float`** — ESAP score for a single layer. Lower is better. Returns 0.0 if all experts kept, inf if zero kept.
- **`esap_score_allocation(model, allocation) -> ESAPResult`** — ESAP score across all layers, weighted by router entropy.
- **`create_uniform_allocation(model, target_sparsity) -> PruningAllocation`** — Uniform pruning baseline.
- **`create_random_allocation(model, target_total_keep, rng) -> PruningAllocation`** — Random allocation respecting total budget.
- **`evolutionary_search(model, config, callback=None) -> ESAPResult`** — Run evolutionary search. Optional `callback(gen, best_result)` called each generation.
- **`apply_pruning(model, allocation) -> list[list[int]]`** — Get sorted expert indices to keep per layer.
- **`compute_sparsity(model, allocation) -> float`** — Fraction of experts pruned (0 to 1).
- **`build_synthetic_model(num_layers=8, experts_per_layer=8, num_tokens=256, expert_dim=64, top_k=2, seed=42) -> MoEModelConfig`** — Build a synthetic model with realistic routing patterns for testing.

### Genetic operators

- **`mutate_allocation(allocation, model, target_total_keep, rng, mutation_rate=0.3) -> PruningAllocation`** — Shift experts between layers while preserving budget.
- **`crossover_allocations(parent_a, parent_b, model, target_total_keep, rng) -> PruningAllocation`** — Single-point crossover with budget repair.
- **`tournament_select(population, tournament_size, rng) -> ESAPResult`** — Tournament selection (pick best from random subset).

## Architecture

Single-module Python library in `moe_prune.py` (~700 lines):

- **Data structures** (lines 23-91): Dataclasses for `ExpertInfo`, `MoELayerConfig`, `MoEModelConfig`, `PruningAllocation`, `ESAPResult`, `EvolutionConfig`
- **ESAP metric** (lines 97-263): Router entropy, activation frequencies, expert ranking, per-layer and full-model ESAP scoring using KL divergence of routing distributions
- **Evolutionary search** (lines 270-541): Allocation generation (uniform/random), mutation, crossover, budget repair, tournament selection, main search loop with elitism
- **Pruning execution** (lines 548-579): Maps allocations to concrete expert indices, computes achieved sparsity
- **Synthetic model builder** (lines 586-648): Creates test models with Dirichlet-based routing patterns of varying concentration
- **CLI demo** (lines 655-705): `main()` runs a complete demo comparing uniform vs. evolutionary pruning

Test file: `test_moe_prune.py` (~520 lines, 35 tests across 10 test classes).

## License

MIT
