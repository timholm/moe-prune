"""Tests for moe_prune: evolutionary MoE expert pruning framework."""

import math
import random

import numpy as np
import pytest

from moe_prune import (
    ESAPResult,
    EvolutionConfig,
    ExpertInfo,
    MoELayerConfig,
    MoEModelConfig,
    PruningAllocation,
    apply_pruning,
    build_synthetic_model,
    compute_activation_frequencies,
    compute_router_entropy,
    compute_sparsity,
    create_random_allocation,
    create_uniform_allocation,
    crossover_allocations,
    esap_score_allocation,
    esap_score_layer,
    evolutionary_search,
    mutate_allocation,
    rank_experts_in_layer,
    tournament_select,
    _repair_budget,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_model():
    """A small 3-layer, 4-experts-per-layer model with known router logits."""
    rng = np.random.default_rng(0)
    layers = []
    for layer_idx in range(3):
        num_experts = 4
        # Create logits where expert 0 is dominant, expert 3 is weakest
        base = np.array([3.0, 1.0, 0.5, -1.0])
        logits = base[np.newaxis, :] + rng.normal(0, 0.2, size=(50, num_experts))
        logits = logits.astype(np.float32)

        freq = compute_activation_frequencies(logits, top_k=2)
        experts = [
            ExpertInfo(
                layer_idx=layer_idx,
                expert_idx=i,
                weight=rng.standard_normal(16).astype(np.float32),
                activation_freq=float(freq[i]),
            )
            for i in range(num_experts)
        ]
        layers.append(
            MoELayerConfig(
                layer_idx=layer_idx,
                num_experts=num_experts,
                experts=experts,
                router_logits=logits,
            )
        )
    return MoEModelConfig(layers=layers, top_k=2)


@pytest.fixture
def synthetic_model():
    """Standard synthetic model for integration tests."""
    return build_synthetic_model(num_layers=4, experts_per_layer=6, num_tokens=100)


# ---------------------------------------------------------------------------
# Router entropy tests
# ---------------------------------------------------------------------------

class TestRouterEntropy:
    def test_uniform_distribution_has_max_entropy(self):
        """Uniform logits should produce maximum entropy."""
        logits = np.zeros((10, 4))
        entropy = compute_router_entropy(logits)
        expected = math.log(4)
        np.testing.assert_allclose(entropy, expected, atol=1e-5)

    def test_peaked_distribution_has_low_entropy(self):
        """A strongly peaked distribution should have low entropy."""
        logits = np.array([[100.0, -100.0, -100.0, -100.0]])
        entropy = compute_router_entropy(logits)
        assert entropy[0] < 0.01

    def test_entropy_shape(self):
        """Output shape should be (num_tokens,)."""
        logits = np.random.randn(20, 8)
        entropy = compute_router_entropy(logits)
        assert entropy.shape == (20,)

    def test_entropy_non_negative(self):
        """Entropy should always be non-negative."""
        logits = np.random.randn(50, 6)
        entropy = compute_router_entropy(logits)
        assert np.all(entropy >= -1e-10)


# ---------------------------------------------------------------------------
# Activation frequency tests
# ---------------------------------------------------------------------------

class TestActivationFrequencies:
    def test_frequencies_sum_to_top_k(self):
        """Total activation frequency should equal top_k."""
        logits = np.random.randn(100, 8)
        freqs = compute_activation_frequencies(logits, top_k=2)
        np.testing.assert_allclose(freqs.sum(), 2.0, atol=1e-10)

    def test_dominant_expert_gets_high_frequency(self):
        """An expert with much higher logits should be activated most often."""
        logits = np.zeros((100, 4))
        logits[:, 0] = 10.0  # Expert 0 is dominant
        logits[:, 1] = 5.0   # Expert 1 is second
        freqs = compute_activation_frequencies(logits, top_k=2)
        assert freqs[0] == 1.0  # Always selected
        assert freqs[1] == 1.0  # Always second

    def test_frequency_values_in_range(self):
        """Each expert's frequency should be between 0 and 1."""
        logits = np.random.randn(200, 8)
        freqs = compute_activation_frequencies(logits, top_k=2)
        assert np.all(freqs >= 0)
        assert np.all(freqs <= 1.0 + 1e-10)


# ---------------------------------------------------------------------------
# Expert ranking tests
# ---------------------------------------------------------------------------

class TestRankExperts:
    def test_ranking_order(self, simple_model):
        """Expert 0 (highest logits) should be ranked first."""
        layer = simple_model.layers[0]
        ranking = rank_experts_in_layer(layer, top_k=2)
        assert ranking[0] == 0  # Most frequently activated

    def test_ranking_length(self, simple_model):
        """Ranking should include all experts."""
        layer = simple_model.layers[0]
        ranking = rank_experts_in_layer(layer, top_k=2)
        assert len(ranking) == 4
        assert set(ranking) == {0, 1, 2, 3}

    def test_ranking_without_router_logits(self):
        """Should fall back to stored activation_freq when no logits."""
        experts = [
            ExpertInfo(0, i, np.zeros(4), activation_freq=freq)
            for i, freq in enumerate([0.1, 0.8, 0.3, 0.5])
        ]
        layer = MoELayerConfig(layer_idx=0, num_experts=4, experts=experts)
        ranking = rank_experts_in_layer(layer, top_k=2)
        assert ranking[0] == 1  # Highest freq


# ---------------------------------------------------------------------------
# ESAP score tests
# ---------------------------------------------------------------------------

class TestESAPScore:
    def test_no_pruning_gives_zero_score(self, simple_model):
        """Keeping all experts should give a score of 0."""
        layer = simple_model.layers[0]
        score = esap_score_layer(layer, keep_count=4, top_k=2)
        assert score == 0.0

    def test_more_pruning_gives_higher_score(self, simple_model):
        """Pruning more experts should increase the ESAP score."""
        layer = simple_model.layers[0]
        score_keep3 = esap_score_layer(layer, keep_count=3, top_k=2)
        score_keep2 = esap_score_layer(layer, keep_count=2, top_k=2)
        assert score_keep2 > score_keep3

    def test_score_non_negative(self, simple_model):
        """ESAP score should always be non-negative."""
        for layer in simple_model.layers:
            for k in range(1, layer.num_experts + 1):
                score = esap_score_layer(layer, keep_count=k, top_k=2)
                assert score >= 0.0

    def test_full_allocation_score(self, simple_model):
        """Full model allocation scoring should work end-to-end."""
        alloc = PruningAllocation(keep_counts=[3, 3, 3])
        result = esap_score_allocation(simple_model, alloc)
        assert result.score >= 0
        assert len(result.per_layer_scores) == 3
        assert result.allocation is alloc

    def test_zero_keep_gives_inf(self, simple_model):
        """Keeping zero experts should give infinite score."""
        layer = simple_model.layers[0]
        score = esap_score_layer(layer, keep_count=0, top_k=2)
        assert score == float("inf")

    def test_score_without_router_logits(self):
        """ESAP should work with activation-freq fallback."""
        experts = [
            ExpertInfo(0, i, np.zeros(4), activation_freq=freq)
            for i, freq in enumerate([0.8, 0.6, 0.4, 0.2])
        ]
        layer = MoELayerConfig(layer_idx=0, num_experts=4, experts=experts)
        score = esap_score_layer(layer, keep_count=2, top_k=2)
        # Should equal sum of pruned expert frequencies
        assert abs(score - 0.6) < 1e-10  # 0.4 + 0.2 = 0.6


# ---------------------------------------------------------------------------
# Allocation tests
# ---------------------------------------------------------------------------

class TestAllocations:
    def test_uniform_allocation(self, simple_model):
        """Uniform allocation should keep same count per layer."""
        alloc = create_uniform_allocation(simple_model, target_sparsity=0.5)
        assert alloc.keep_counts == [2, 2, 2]

    def test_uniform_keeps_at_least_one(self):
        """Even at high sparsity, at least 1 expert per layer is kept."""
        layers = [MoELayerConfig(i, 4) for i in range(3)]
        model = MoEModelConfig(layers=layers)
        alloc = create_uniform_allocation(model, target_sparsity=0.99)
        assert all(k >= 1 for k in alloc.keep_counts)

    def test_random_allocation_respects_budget(self, simple_model):
        """Random allocation should have exactly the target total kept."""
        rng = random.Random(42)
        alloc = create_random_allocation(simple_model, target_total_keep=6, rng=rng)
        assert alloc.total_kept == 6

    def test_random_allocation_min_per_layer(self, simple_model):
        """Each layer should keep at least 1 expert."""
        rng = random.Random(42)
        alloc = create_random_allocation(simple_model, target_total_keep=6, rng=rng)
        assert all(k >= 1 for k in alloc.keep_counts)

    def test_random_allocation_max_per_layer(self, simple_model):
        """No layer should keep more experts than it has."""
        rng = random.Random(42)
        alloc = create_random_allocation(simple_model, target_total_keep=10, rng=rng)
        for k, layer in zip(alloc.keep_counts, simple_model.layers):
            assert k <= layer.num_experts

    def test_random_allocation_budget_too_small(self, simple_model):
        """Should raise when budget is smaller than number of layers."""
        rng = random.Random(42)
        with pytest.raises(ValueError, match="Cannot keep"):
            create_random_allocation(simple_model, target_total_keep=2, rng=rng)

    def test_total_kept_property(self):
        """PruningAllocation.total_kept should sum keep counts."""
        alloc = PruningAllocation(keep_counts=[2, 3, 4])
        assert alloc.total_kept == 9

    def test_experts_pruned(self, simple_model):
        """experts_pruned should compute correct number."""
        alloc = PruningAllocation(keep_counts=[2, 2, 2])
        assert alloc.experts_pruned(simple_model) == 6


# ---------------------------------------------------------------------------
# Mutation and crossover tests
# ---------------------------------------------------------------------------

class TestGeneticOperators:
    def test_mutation_preserves_budget(self, simple_model):
        """Mutation should not change the total number of kept experts."""
        rng = random.Random(42)
        alloc = PruningAllocation(keep_counts=[2, 2, 2])
        for _ in range(20):
            mutated = mutate_allocation(alloc, simple_model, 6, rng, mutation_rate=0.8)
            assert mutated.total_kept == 6

    def test_mutation_respects_bounds(self, simple_model):
        """Mutated counts should stay within [1, num_experts]."""
        rng = random.Random(42)
        alloc = PruningAllocation(keep_counts=[2, 2, 2])
        for _ in range(20):
            mutated = mutate_allocation(alloc, simple_model, 6, rng, mutation_rate=1.0)
            for k, layer in zip(mutated.keep_counts, simple_model.layers):
                assert 1 <= k <= layer.num_experts

    def test_crossover_preserves_budget(self, simple_model):
        """Crossover should produce a child with the correct budget."""
        rng = random.Random(42)
        parent_a = PruningAllocation(keep_counts=[3, 2, 1])
        parent_b = PruningAllocation(keep_counts=[1, 2, 3])
        for _ in range(20):
            child = crossover_allocations(parent_a, parent_b, simple_model, 6, rng)
            assert child.total_kept == 6

    def test_crossover_respects_bounds(self, simple_model):
        """Crossover child should stay within per-layer bounds."""
        rng = random.Random(42)
        parent_a = PruningAllocation(keep_counts=[3, 2, 1])
        parent_b = PruningAllocation(keep_counts=[1, 3, 2])
        for _ in range(20):
            child = crossover_allocations(parent_a, parent_b, simple_model, 6, rng)
            for k, layer in zip(child.keep_counts, simple_model.layers):
                assert 1 <= k <= layer.num_experts

    def test_repair_budget_adds(self):
        """_repair_budget should add experts when under budget."""
        layers = [MoELayerConfig(i, 4) for i in range(3)]
        model = MoEModelConfig(layers=layers)
        rng = random.Random(0)
        repaired = _repair_budget([1, 1, 1], model, target=6, rng=rng)
        assert sum(repaired) == 6

    def test_repair_budget_removes(self):
        """_repair_budget should remove experts when over budget."""
        layers = [MoELayerConfig(i, 4) for i in range(3)]
        model = MoEModelConfig(layers=layers)
        rng = random.Random(0)
        repaired = _repair_budget([4, 4, 4], model, target=6, rng=rng)
        assert sum(repaired) == 6


# ---------------------------------------------------------------------------
# Tournament selection tests
# ---------------------------------------------------------------------------

class TestTournamentSelection:
    def test_selects_from_population(self):
        """Selected individual should be from the population."""
        alloc = PruningAllocation(keep_counts=[2, 2])
        pop = [
            ESAPResult(allocation=alloc, score=s, per_layer_scores=[s / 2, s / 2])
            for s in [0.5, 0.3, 0.8, 0.1]
        ]
        rng = random.Random(42)
        selected = tournament_select(pop, 3, rng)
        assert selected in pop

    def test_tends_to_select_better(self):
        """Over many selections, better candidates should be picked more often."""
        alloc = PruningAllocation(keep_counts=[2, 2])
        pop = [
            ESAPResult(allocation=alloc, score=s, per_layer_scores=[s])
            for s in [10.0, 5.0, 1.0, 0.1]
        ]
        rng = random.Random(42)
        scores = [tournament_select(pop, 3, rng).score for _ in range(100)]
        avg = sum(scores) / len(scores)
        # Average should be below the median (better than random)
        assert avg < 5.0


# ---------------------------------------------------------------------------
# Evolutionary search integration tests
# ---------------------------------------------------------------------------

class TestEvolutionarySearch:
    def test_search_finds_valid_allocation(self, synthetic_model):
        """Search should return a valid allocation within budget."""
        config = EvolutionConfig(
            population_size=10,
            num_generations=10,
            target_sparsity=0.5,
            seed=42,
        )
        result = evolutionary_search(synthetic_model, config)
        total = synthetic_model.total_experts
        target_keep = round(total * 0.5)

        assert result.score >= 0
        assert result.allocation.total_kept == target_keep
        assert len(result.per_layer_scores) == synthetic_model.num_layers

    def test_search_beats_or_matches_uniform(self, synthetic_model):
        """Evolutionary search should be at least as good as uniform pruning."""
        config = EvolutionConfig(
            population_size=20,
            num_generations=30,
            target_sparsity=0.5,
            seed=42,
        )
        best = evolutionary_search(synthetic_model, config)

        uniform = create_uniform_allocation(synthetic_model, 0.5)
        # Repair uniform to match the same budget
        rng = random.Random(42)
        total = synthetic_model.total_experts
        target_keep = max(
            synthetic_model.num_layers,
            round(total * 0.5),
        )
        uniform.keep_counts = _repair_budget(
            uniform.keep_counts, synthetic_model, target_keep, rng
        )
        uniform_result = esap_score_allocation(synthetic_model, uniform)

        assert best.score <= uniform_result.score + 1e-10

    def test_search_callback_called(self, synthetic_model):
        """Callback should be called for each generation."""
        generations_seen = []

        def cb(gen, best):
            generations_seen.append(gen)

        config = EvolutionConfig(
            population_size=5, num_generations=5, target_sparsity=0.5, seed=0
        )
        evolutionary_search(synthetic_model, config, callback=cb)
        assert generations_seen == [0, 1, 2, 3, 4]

    def test_deterministic_with_seed(self, synthetic_model):
        """Same seed should produce same result."""
        config = EvolutionConfig(
            population_size=10, num_generations=10, target_sparsity=0.5, seed=99
        )
        r1 = evolutionary_search(synthetic_model, config)
        r2 = evolutionary_search(synthetic_model, config)
        assert r1.score == r2.score
        assert r1.allocation.keep_counts == r2.allocation.keep_counts


# ---------------------------------------------------------------------------
# Pruning application tests
# ---------------------------------------------------------------------------

class TestApplyPruning:
    def test_correct_number_of_experts_kept(self, simple_model):
        """apply_pruning should return correct number of experts per layer."""
        alloc = PruningAllocation(keep_counts=[2, 3, 1])
        kept = apply_pruning(simple_model, alloc)
        assert len(kept) == 3
        assert len(kept[0]) == 2
        assert len(kept[1]) == 3
        assert len(kept[2]) == 1

    def test_kept_experts_are_sorted(self, simple_model):
        """Kept expert indices should be sorted."""
        alloc = PruningAllocation(keep_counts=[3, 3, 3])
        kept = apply_pruning(simple_model, alloc)
        for layer_kept in kept:
            assert layer_kept == sorted(layer_kept)

    def test_kept_experts_are_valid_indices(self, simple_model):
        """All kept indices should be valid expert indices."""
        alloc = PruningAllocation(keep_counts=[2, 2, 2])
        kept = apply_pruning(simple_model, alloc)
        for layer_idx, layer_kept in enumerate(kept):
            for idx in layer_kept:
                assert 0 <= idx < simple_model.layers[layer_idx].num_experts


# ---------------------------------------------------------------------------
# Sparsity computation tests
# ---------------------------------------------------------------------------

class TestSparsity:
    def test_no_pruning_zero_sparsity(self, simple_model):
        """Keeping all experts should give 0% sparsity."""
        alloc = PruningAllocation(keep_counts=[4, 4, 4])
        assert compute_sparsity(simple_model, alloc) == 0.0

    def test_half_pruning(self, simple_model):
        """Pruning half the experts should give 50% sparsity."""
        alloc = PruningAllocation(keep_counts=[2, 2, 2])
        assert abs(compute_sparsity(simple_model, alloc) - 0.5) < 1e-10

    def test_empty_model(self):
        """Empty model should give 0 sparsity."""
        model = MoEModelConfig(layers=[])
        alloc = PruningAllocation(keep_counts=[])
        assert compute_sparsity(model, alloc) == 0.0


# ---------------------------------------------------------------------------
# Synthetic model builder tests
# ---------------------------------------------------------------------------

class TestBuildSyntheticModel:
    def test_model_structure(self):
        """Synthetic model should have correct structure."""
        model = build_synthetic_model(num_layers=4, experts_per_layer=6)
        assert model.num_layers == 4
        assert model.total_experts == 24
        assert all(layer.num_experts == 6 for layer in model.layers)

    def test_router_logits_present(self):
        """All layers should have router logits."""
        model = build_synthetic_model(num_tokens=50)
        for layer in model.layers:
            assert layer.router_logits is not None
            assert layer.router_logits.shape == (50, 8)

    def test_expert_weights_present(self):
        """All experts should have weight vectors."""
        model = build_synthetic_model(expert_dim=32)
        for layer in model.layers:
            for expert in layer.experts:
                assert expert.weight.shape == (32,)

    def test_deterministic(self):
        """Same seed should produce same model."""
        m1 = build_synthetic_model(seed=123)
        m2 = build_synthetic_model(seed=123)
        for l1, l2 in zip(m1.layers, m2.layers):
            np.testing.assert_array_equal(l1.router_logits, l2.router_logits)


# ---------------------------------------------------------------------------
# MoEModelConfig property tests
# ---------------------------------------------------------------------------

class TestModelConfig:
    def test_num_layers(self, simple_model):
        assert simple_model.num_layers == 3

    def test_total_experts(self, simple_model):
        assert simple_model.total_experts == 12
