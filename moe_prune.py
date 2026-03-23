"""
moe_prune: Evolutionary pruning framework for Sparse Mixture-of-Experts models.

Finds optimal non-uniform layer-wise expert allocations using an evolutionary
search guided by ESAP (Expert Speculative Assessment for Pruning), a metric
inspired by speculative decoding that cheaply evaluates pruning candidates
without full autoregressive decoding.

Reference: https://arxiv.org/abs/2603.06003
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ExpertInfo:
    """Metadata for a single expert in a MoE layer."""
    layer_idx: int
    expert_idx: int
    weight: np.ndarray  # flattened parameter vector
    activation_freq: float = 0.0  # how often this expert is routed to


@dataclass
class MoELayerConfig:
    """Configuration for one MoE layer."""
    layer_idx: int
    num_experts: int
    experts: list[ExpertInfo] = field(default_factory=list)
    router_logits: np.ndarray | None = None  # (num_tokens, num_experts)


@dataclass
class MoEModelConfig:
    """Full MoE model configuration for pruning."""
    layers: list[MoELayerConfig]
    top_k: int = 2  # number of experts activated per token

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def total_experts(self) -> int:
        return sum(layer.num_experts for layer in self.layers)


@dataclass
class PruningAllocation:
    """A layer-wise expert allocation: how many experts to keep per layer."""
    keep_counts: list[int]  # keep_counts[i] = number of experts kept in layer i

    @property
    def total_kept(self) -> int:
        return sum(self.keep_counts)

    def experts_pruned(self, model: MoEModelConfig) -> int:
        return model.total_experts - self.total_kept


@dataclass
class ESAPResult:
    """Result of ESAP evaluation for a pruning candidate."""
    allocation: PruningAllocation
    score: float  # lower is better (divergence from full model)
    per_layer_scores: list[float]


@dataclass
class EvolutionConfig:
    """Configuration for the evolutionary search."""
    population_size: int = 20
    num_generations: int = 50
    mutation_rate: float = 0.3
    crossover_rate: float = 0.5
    elite_count: int = 2
    target_sparsity: float = 0.5  # fraction of experts to prune
    seed: int | None = None


# ---------------------------------------------------------------------------
# ESAP metric – Expert Speculative Assessment for Pruning
# ---------------------------------------------------------------------------

def compute_router_entropy(router_logits: np.ndarray) -> np.ndarray:
    """Compute per-token entropy of router probability distribution.

    Args:
        router_logits: shape (num_tokens, num_experts)

    Returns:
        Entropy per token, shape (num_tokens,)
    """
    # softmax
    shifted = router_logits - router_logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    # entropy: -sum(p * log(p)), with 0*log(0) = 0
    log_probs = np.log(probs + 1e-12)
    entropy = -np.sum(probs * log_probs, axis=1)
    return entropy


def compute_activation_frequencies(
    router_logits: np.ndarray, top_k: int
) -> np.ndarray:
    """Compute how frequently each expert is activated across tokens.

    Args:
        router_logits: shape (num_tokens, num_experts)
        top_k: number of experts selected per token

    Returns:
        Activation frequency per expert, shape (num_experts,)
    """
    num_tokens, num_experts = router_logits.shape
    top_indices = np.argpartition(-router_logits, top_k, axis=1)[:, :top_k]
    counts = np.zeros(num_experts, dtype=np.float64)
    for token_idx in range(num_tokens):
        for expert_idx in top_indices[token_idx]:
            counts[expert_idx] += 1
    return counts / num_tokens


def rank_experts_in_layer(layer: MoELayerConfig, top_k: int) -> list[int]:
    """Rank experts in a layer by importance (most important first).

    Importance is based on activation frequency from router logits. If router
    logits are unavailable, falls back to stored activation_freq on ExpertInfo.

    Args:
        layer: the MoE layer config
        top_k: number of experts activated per token

    Returns:
        Expert indices sorted by decreasing importance.
    """
    if layer.router_logits is not None:
        freqs = compute_activation_frequencies(layer.router_logits, top_k)
    else:
        freqs = np.array([e.activation_freq for e in layer.experts])

    return list(np.argsort(-freqs))


def esap_score_layer(
    layer: MoELayerConfig,
    keep_count: int,
    top_k: int,
) -> float:
    """Compute ESAP score for a single layer with a given keep count.

    The ESAP metric measures the divergence between the full routing
    distribution and the pruned routing distribution. Inspired by speculative
    decoding, it uses the router logits to estimate the quality loss from
    pruning without running full forward passes.

    The score is the average KL divergence between the original top-k routing
    distribution and the restricted one using only the kept experts.

    Args:
        layer: MoE layer configuration with router_logits.
        keep_count: number of experts to keep.
        top_k: number of experts routed per token.

    Returns:
        ESAP score (non-negative; lower is better).
    """
    if layer.router_logits is None:
        # Fallback: use activation frequency as proxy
        freqs = np.array([e.activation_freq for e in layer.experts])
        ranking = np.argsort(-freqs)
        kept = set(ranking[:keep_count].tolist())
        # Score = total activation mass of pruned experts
        pruned_mass = sum(freqs[i] for i in range(len(freqs)) if i not in kept)
        return float(pruned_mass)

    router_logits = layer.router_logits  # (num_tokens, num_experts)
    num_tokens, num_experts = router_logits.shape

    if keep_count >= num_experts:
        return 0.0
    if keep_count <= 0:
        return float("inf")

    # Determine which experts to keep (by activation frequency)
    ranking = rank_experts_in_layer(layer, top_k)
    kept_experts = set(ranking[:keep_count])

    # Compute softmax over full set
    shifted = router_logits - router_logits.max(axis=1, keepdims=True)
    exp_full = np.exp(shifted)
    probs_full = exp_full / exp_full.sum(axis=1, keepdims=True)

    # Compute softmax over kept experts only
    mask = np.full(num_experts, -1e9)
    for idx in kept_experts:
        mask[idx] = 0.0
    masked_logits = router_logits + mask[np.newaxis, :]
    shifted_masked = masked_logits - masked_logits.max(axis=1, keepdims=True)
    exp_masked = np.exp(shifted_masked)
    probs_pruned = exp_masked / exp_masked.sum(axis=1, keepdims=True)

    # KL divergence: D_KL(full || pruned) averaged over tokens
    # Only consider the top-k experts from the full distribution for
    # practical relevance (speculative decoding analogy).
    eps = 1e-12
    kl_per_token = np.sum(
        probs_full * (np.log(probs_full + eps) - np.log(probs_pruned + eps)),
        axis=1,
    )
    return float(np.mean(kl_per_token))


def esap_score_allocation(
    model: MoEModelConfig,
    allocation: PruningAllocation,
) -> ESAPResult:
    """Compute ESAP score for a full pruning allocation across all layers.

    Args:
        model: the MoE model configuration
        allocation: layer-wise expert keep counts

    Returns:
        ESAPResult with total and per-layer scores.
    """
    per_layer = []
    for layer, keep_count in zip(model.layers, allocation.keep_counts):
        score = esap_score_layer(layer, keep_count, model.top_k)
        per_layer.append(score)

    # Weighted sum — layers with higher router entropy are weighted more
    # since pruning them is riskier.
    weights = []
    for layer in model.layers:
        if layer.router_logits is not None:
            entropy = float(np.mean(compute_router_entropy(layer.router_logits)))
        else:
            entropy = 1.0
        weights.append(entropy)

    total_weight = sum(weights) or 1.0
    normalized_weights = [w / total_weight for w in weights]
    total_score = sum(s * w for s, w in zip(per_layer, normalized_weights))

    return ESAPResult(
        allocation=allocation,
        score=total_score,
        per_layer_scores=per_layer,
    )


# ---------------------------------------------------------------------------
# Evolutionary search
# ---------------------------------------------------------------------------

def create_uniform_allocation(
    model: MoEModelConfig, target_sparsity: float
) -> PruningAllocation:
    """Create a uniform pruning allocation (same fraction pruned per layer).

    Args:
        model: the MoE model config
        target_sparsity: fraction of experts to prune (0 to 1)

    Returns:
        PruningAllocation with uniform keep counts.
    """
    keep_counts = []
    for layer in model.layers:
        keep = max(1, round(layer.num_experts * (1 - target_sparsity)))
        keep_counts.append(keep)
    return PruningAllocation(keep_counts=keep_counts)


def create_random_allocation(
    model: MoEModelConfig, target_total_keep: int, rng: random.Random
) -> PruningAllocation:
    """Create a random allocation that respects the total expert budget.

    Each layer keeps at least 1 expert and at most all its experts.
    The total number of kept experts equals target_total_keep.

    Args:
        model: the MoE model config
        target_total_keep: total number of experts to retain
        rng: random number generator

    Returns:
        PruningAllocation with randomized keep counts.
    """
    num_layers = model.num_layers
    max_per_layer = [layer.num_experts for layer in model.layers]

    # Start with minimum 1 per layer
    keep_counts = [1] * num_layers
    remaining = target_total_keep - num_layers

    if remaining < 0:
        raise ValueError(
            f"Cannot keep {target_total_keep} experts with {num_layers} layers "
            f"(need at least {num_layers})."
        )

    # Distribute remaining budget randomly
    eligible = [i for i in range(num_layers) if keep_counts[i] < max_per_layer[i]]
    while remaining > 0 and eligible:
        idx = rng.choice(eligible)
        keep_counts[idx] += 1
        remaining -= 1
        if keep_counts[idx] >= max_per_layer[idx]:
            eligible.remove(idx)

    return PruningAllocation(keep_counts=keep_counts)


def mutate_allocation(
    allocation: PruningAllocation,
    model: MoEModelConfig,
    target_total_keep: int,
    rng: random.Random,
    mutation_rate: float = 0.3,
) -> PruningAllocation:
    """Mutate a pruning allocation by shifting experts between layers.

    Randomly selects two layers and moves one expert from the donor to the
    receiver, keeping the total budget constant.

    Args:
        allocation: the allocation to mutate
        model: the MoE model config
        target_total_keep: total expert budget
        rng: random number generator
        mutation_rate: probability of mutating

    Returns:
        A new (possibly mutated) PruningAllocation.
    """
    new_counts = list(allocation.keep_counts)

    num_mutations = max(1, int(len(new_counts) * mutation_rate))
    for _ in range(num_mutations):
        if rng.random() > mutation_rate:
            continue

        # Find layers that can donate (keep > 1) and receive (keep < max)
        donors = [
            i for i in range(len(new_counts)) if new_counts[i] > 1
        ]
        receivers = [
            i
            for i in range(len(new_counts))
            if new_counts[i] < model.layers[i].num_experts
        ]

        if not donors or not receivers:
            break

        donor = rng.choice(donors)
        receiver = rng.choice([r for r in receivers if r != donor] or receivers)

        new_counts[donor] -= 1
        new_counts[receiver] += 1

    return PruningAllocation(keep_counts=new_counts)


def crossover_allocations(
    parent_a: PruningAllocation,
    parent_b: PruningAllocation,
    model: MoEModelConfig,
    target_total_keep: int,
    rng: random.Random,
) -> PruningAllocation:
    """Single-point crossover of two allocations with budget repair.

    After crossover, adjusts keep counts to meet the target budget.

    Args:
        parent_a: first parent allocation
        parent_b: second parent allocation
        model: the MoE model config
        target_total_keep: total expert budget
        rng: random number generator

    Returns:
        A new child PruningAllocation.
    """
    n = len(parent_a.keep_counts)
    crossover_point = rng.randint(1, n - 1)

    child_counts = (
        parent_a.keep_counts[:crossover_point]
        + parent_b.keep_counts[crossover_point:]
    )

    # Repair to meet budget
    child_counts = _repair_budget(child_counts, model, target_total_keep, rng)
    return PruningAllocation(keep_counts=child_counts)


def _repair_budget(
    keep_counts: list[int],
    model: MoEModelConfig,
    target: int,
    rng: random.Random,
) -> list[int]:
    """Adjust keep counts to meet the target total budget."""
    counts = list(keep_counts)

    # Enforce per-layer bounds
    for i in range(len(counts)):
        counts[i] = max(1, min(counts[i], model.layers[i].num_experts))

    current = sum(counts)

    while current > target:
        # Remove from a random over-minimum layer
        donors = [i for i in range(len(counts)) if counts[i] > 1]
        if not donors:
            break
        idx = rng.choice(donors)
        counts[idx] -= 1
        current -= 1

    while current < target:
        # Add to a random under-maximum layer
        receivers = [
            i
            for i in range(len(counts))
            if counts[i] < model.layers[i].num_experts
        ]
        if not receivers:
            break
        idx = rng.choice(receivers)
        counts[idx] += 1
        current += 1

    return counts


def tournament_select(
    population: list[ESAPResult], tournament_size: int, rng: random.Random
) -> ESAPResult:
    """Tournament selection: pick the best from a random subset."""
    contestants = rng.sample(population, min(tournament_size, len(population)))
    return min(contestants, key=lambda r: r.score)


def evolutionary_search(
    model: MoEModelConfig,
    config: EvolutionConfig,
    callback: Callable[[int, ESAPResult], None] | None = None,
) -> ESAPResult:
    """Run evolutionary search to find optimal non-uniform expert allocation.

    Searches over the space of layer-wise keep counts to minimize the ESAP
    score while respecting the target sparsity budget.

    Args:
        model: the MoE model configuration with router logits
        config: evolution hyperparameters
        callback: optional function called each generation with (gen, best_result)

    Returns:
        Best ESAPResult found across all generations.
    """
    rng = random.Random(config.seed)

    total_experts = model.total_experts
    target_keep = max(
        model.num_layers,  # at least 1 per layer
        round(total_experts * (1 - config.target_sparsity)),
    )

    # Initialize population
    population: list[ESAPResult] = []

    # Always include the uniform allocation
    uniform = create_uniform_allocation(model, config.target_sparsity)
    uniform.keep_counts = _repair_budget(
        uniform.keep_counts, model, target_keep, rng
    )
    population.append(esap_score_allocation(model, uniform))

    # Fill remaining population with random allocations
    while len(population) < config.population_size:
        alloc = create_random_allocation(model, target_keep, rng)
        population.append(esap_score_allocation(model, alloc))

    best_ever = min(population, key=lambda r: r.score)

    for gen in range(config.num_generations):
        # Sort by fitness (lower score = better)
        population.sort(key=lambda r: r.score)

        # Elitism: keep top individuals
        next_gen = population[: config.elite_count]

        # Fill rest with crossover + mutation
        while len(next_gen) < config.population_size:
            if rng.random() < config.crossover_rate and len(population) >= 2:
                p1 = tournament_select(population, 3, rng)
                p2 = tournament_select(population, 3, rng)
                child_alloc = crossover_allocations(
                    p1.allocation, p2.allocation, model, target_keep, rng
                )
            else:
                parent = tournament_select(population, 3, rng)
                child_alloc = PruningAllocation(
                    keep_counts=list(parent.allocation.keep_counts)
                )

            child_alloc = mutate_allocation(
                child_alloc, model, target_keep, rng, config.mutation_rate
            )
            child_result = esap_score_allocation(model, child_alloc)
            next_gen.append(child_result)

        population = next_gen
        gen_best = min(population, key=lambda r: r.score)
        if gen_best.score < best_ever.score:
            best_ever = gen_best

        if callback:
            callback(gen, best_ever)

    return best_ever


# ---------------------------------------------------------------------------
# Pruning execution
# ---------------------------------------------------------------------------

def apply_pruning(
    model: MoEModelConfig, allocation: PruningAllocation
) -> list[list[int]]:
    """Determine which expert indices to keep per layer based on allocation.

    Experts are selected by importance ranking (activation frequency).

    Args:
        model: the MoE model config
        allocation: the pruning allocation

    Returns:
        List of lists: kept_experts[layer_idx] = [expert indices to keep].
    """
    kept_experts = []
    for layer, keep_count in zip(model.layers, allocation.keep_counts):
        ranking = rank_experts_in_layer(layer, model.top_k)
        kept = sorted(ranking[:keep_count])
        kept_experts.append(kept)
    return kept_experts


def compute_sparsity(model: MoEModelConfig, allocation: PruningAllocation) -> float:
    """Compute the actual sparsity achieved by an allocation.

    Returns:
        Fraction of experts pruned (0 to 1).
    """
    total = model.total_experts
    if total == 0:
        return 0.0
    return 1.0 - (allocation.total_kept / total)


# ---------------------------------------------------------------------------
# Model construction helpers (for testing / standalone use)
# ---------------------------------------------------------------------------

def build_synthetic_model(
    num_layers: int = 8,
    experts_per_layer: int = 8,
    num_tokens: int = 256,
    expert_dim: int = 64,
    top_k: int = 2,
    seed: int = 42,
) -> MoEModelConfig:
    """Build a synthetic MoE model for testing and demonstration.

    Creates realistic router logits with varying expert importance patterns
    across layers (some layers have concentrated routing, others more uniform).

    Args:
        num_layers: number of MoE layers
        experts_per_layer: experts per layer
        num_tokens: calibration tokens for router logits
        expert_dim: dimension of expert weight vectors
        top_k: experts activated per token
        seed: random seed

    Returns:
        A fully-configured MoEModelConfig.
    """
    rng = np.random.default_rng(seed)
    layers = []

    for layer_idx in range(num_layers):
        # Vary concentration across layers: some layers have dominant experts,
        # others have more uniform routing.
        concentration = 0.5 + 2.0 * (layer_idx / max(num_layers - 1, 1))

        # Generate Dirichlet-based router logits to simulate realistic routing
        base_probs = rng.dirichlet(
            np.full(experts_per_layer, concentration)
        )
        # Create token-level logits by adding noise to the base pattern
        logits = np.log(base_probs + 1e-8)[np.newaxis, :] + rng.normal(
            0, 0.5, size=(num_tokens, experts_per_layer)
        )

        experts = []
        freq = compute_activation_frequencies(logits, top_k)
        for expert_idx in range(experts_per_layer):
            experts.append(
                ExpertInfo(
                    layer_idx=layer_idx,
                    expert_idx=expert_idx,
                    weight=rng.standard_normal(expert_dim).astype(np.float32),
                    activation_freq=float(freq[expert_idx]),
                )
            )

        layers.append(
            MoELayerConfig(
                layer_idx=layer_idx,
                num_experts=experts_per_layer,
                experts=experts,
                router_logits=logits.astype(np.float32),
            )
        )

    return MoEModelConfig(layers=layers, top_k=top_k)


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run a demonstration of the evolutionary MoE pruning framework."""
    print("Building synthetic MoE model (8 layers, 8 experts each)...")
    model = build_synthetic_model()
    print(f"Total experts: {model.total_experts}")

    target_sparsity = 0.5
    print(f"\nTarget sparsity: {target_sparsity:.0%}")

    # Baseline: uniform pruning
    uniform_alloc = create_uniform_allocation(model, target_sparsity)
    uniform_result = esap_score_allocation(model, uniform_alloc)
    print(f"\nUniform pruning ESAP score: {uniform_result.score:.6f}")
    print(f"  Keep counts: {uniform_alloc.keep_counts}")
    print(f"  Actual sparsity: {compute_sparsity(model, uniform_alloc):.2%}")

    # Evolutionary search
    print("\nRunning evolutionary search...")
    evo_config = EvolutionConfig(
        population_size=30,
        num_generations=80,
        target_sparsity=target_sparsity,
        seed=123,
    )

    def on_generation(gen: int, best: ESAPResult) -> None:
        if gen % 20 == 0 or gen == evo_config.num_generations - 1:
            print(f"  Gen {gen:3d}: best ESAP = {best.score:.6f}")

    best = evolutionary_search(model, evo_config, callback=on_generation)

    print(f"\nEvolutionary pruning ESAP score: {best.score:.6f}")
    print(f"  Keep counts: {best.allocation.keep_counts}")
    print(f"  Actual sparsity: {compute_sparsity(model, best.allocation):.2%}")

    improvement = (
        (uniform_result.score - best.score) / uniform_result.score * 100
        if uniform_result.score > 0
        else 0
    )
    print(f"\nImprovement over uniform: {improvement:.1f}%")

    # Show which experts to keep
    kept = apply_pruning(model, best.allocation)
    print("\nKept experts per layer:")
    for layer_idx, experts in enumerate(kept):
        print(f"  Layer {layer_idx}: {experts}")


if __name__ == "__main__":
    main()
