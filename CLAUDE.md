# moe-prune

## Build & Test

- Test: `make test` (runs `python3 -m pytest`)
- Lint: `make lint` (runs `python3 -m ruff check .`)
- Demo: `python3 moe_prune.py`

## Architecture

Single-module Python library (`moe_prune.py`) with no subpackages:

- **Data structures**: `ExpertInfo`, `MoELayerConfig`, `MoEModelConfig`, `PruningAllocation`, `ESAPResult`, `EvolutionConfig` — all `@dataclass`
- **ESAP metric**: `compute_router_entropy()` → `compute_activation_frequencies()` → `rank_experts_in_layer()` → `esap_score_layer()` → `esap_score_allocation()`. Scoring uses KL divergence of router softmax distributions, weighted by per-layer entropy
- **Evolutionary search**: `evolutionary_search()` is the entry point. Uses `create_uniform_allocation()` + `create_random_allocation()` for initial population, then iterates with `tournament_select()`, `crossover_allocations()`, `mutate_allocation()`. Budget is enforced by `_repair_budget()`
- **Pruning execution**: `apply_pruning()` maps allocation to expert indices, `compute_sparsity()` computes achieved sparsity
- **Synthetic model**: `build_synthetic_model()` creates test models with Dirichlet-based router logits
- **CLI**: `main()` runs a demo comparing uniform vs evolutionary pruning

Data flow: Router logits → activation frequencies → expert ranking → ESAP score → evolutionary search → pruning allocation → kept expert indices

## Patterns

- All data structures are `@dataclass` with type hints
- NumPy for all numerical computation (no PyTorch/TensorFlow dependency)
- `random.Random` instances for reproducibility (not global state)
- `np.random.default_rng()` for NumPy randomness
- Functions are pure where possible; model configs are not mutated
- ESAP falls back to `activation_freq` when `router_logits` is None
- Budget constraints enforced via `_repair_budget()` after every genetic operation
- Tests use pytest fixtures (`simple_model`, `synthetic_model`) and are organized by test class per component

## Common Tasks

- Add a new scoring metric: Add a function like `esap_score_layer()` that takes `MoELayerConfig`, `keep_count`, `top_k` and returns a float. Wire it into `esap_score_allocation()`. Add tests in a new `TestClass` in `test_moe_prune.py`
- Add a new genetic operator: Follow the pattern of `mutate_allocation()` or `crossover_allocations()` — take allocation + model + target budget + rng, return new `PruningAllocation`. Call `_repair_budget()` to ensure budget compliance. Add to the search loop in `evolutionary_search()`
- Change search strategy: Modify the main loop in `evolutionary_search()`. The population is a `list[ESAPResult]`, sorted by score each generation
- Support a new model architecture: Create `MoELayerConfig` objects with the model's router logits and expert metadata, assemble into `MoEModelConfig`
- Run tests: `make test`
