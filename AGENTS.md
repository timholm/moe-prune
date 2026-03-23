# moe-prune

## Overview

Evolutionary pruning framework for Sparse Mixture-of-Experts (MoE) models. Uses ESAP (Expert Speculative Assessment for Pruning) to cheaply evaluate pruning candidates by measuring KL divergence of router probability distributions, then runs an evolutionary algorithm to find optimal non-uniform layer-wise expert allocations that outperform uniform pruning. Single-file Python library with NumPy as the only dependency.

## Quick Start

```bash
pip install numpy pytest
make test
python3 moe_prune.py
```

## Key Files

- `moe_prune.py` — Entire library: data structures, ESAP metric, evolutionary search, pruning execution, synthetic model builder, CLI demo
- `test_moe_prune.py` — Test suite with 35 tests across 10 test classes covering all components
- `Makefile` — `make test` (pytest), `make lint` (ruff)
- `pyproject.toml` — Project metadata, requires Python >=3.11
- `SPEC.md` — Original requirements and design rationale

## How to Extend

**Add a new pruning metric:** Write a function following the `esap_score_layer(layer, keep_count, top_k) -> float` signature. Integrate it into `esap_score_allocation()` which aggregates per-layer scores with entropy-based weights. Add corresponding tests as a new class in `test_moe_prune.py`.

**Add a new genetic operator:** Follow the pattern of `mutate_allocation()` — accept `(allocation, model, target_total_keep, rng)`, return a new `PruningAllocation`. Always call `_repair_budget()` to enforce per-layer bounds and total budget. Wire it into the main loop in `evolutionary_search()`.

**Support a real model:** Construct `MoELayerConfig` objects with `router_logits` (shape `(num_tokens, num_experts)`) collected from a calibration pass, assemble into `MoEModelConfig(layers=..., top_k=...)`, then call `evolutionary_search()`.

**Add new data structures:** Use `@dataclass` with type hints, matching the existing style. Keep them in the data structures section at the top of `moe_prune.py`.

## Testing

Run all tests:

```bash
make test
```

Tests are organized by component in `test_moe_prune.py`:

- `TestRouterEntropy` — entropy computation correctness
- `TestActivationFrequencies` — frequency sums, dominant expert detection
- `TestRankExperts` — expert importance ranking with and without router logits
- `TestESAPScore` — scoring edge cases (no pruning, full pruning, fallback mode)
- `TestAllocations` — uniform/random allocation generation, budget constraints
- `TestGeneticOperators` — mutation/crossover preserve budget and bounds
- `TestTournamentSelection` — selection bias toward better candidates
- `TestEvolutionarySearch` — integration: valid allocation, beats uniform, determinism
- `TestApplyPruning` — correct expert indices, sorted output
- `TestSparsity` — sparsity computation

To add a test: create a new test method in the relevant class, or add a new `TestX` class. Use the `simple_model` fixture (3 layers, 4 experts, known logits) for unit tests or `synthetic_model` fixture (4 layers, 6 experts) for integration tests.
