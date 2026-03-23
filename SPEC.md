# moe-prune

**Language:** python
**Source:** https://arxiv.org/abs/2603.06003
**Estimated lines:** 280

## Problem

Sparse MoE models are memory-bound because the full expert pool must be stored even though most experts are rarely activated.

## Solution

An evolutionary pruning framework that finds optimal non-uniform layer-wise expert allocations for MoE models. Uses ESAP, a speculative-decoding-inspired metric, to cheaply evaluate pruning candidates without autoregressive decoding. Achieves up to 19.6% improvement over uniform pruning at 50% sparsity. Teams deploying Mixtral or DeepSeek MoE models buy this.

## Expected Files

["moe_prune.py","test_moe_prune.py","README.md"]
