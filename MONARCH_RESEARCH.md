# Monarch — HybridAttention Research

> Part of the [Bastion](https://github.com/JohannaWeb/Bastion) sovereign dev stack.  
> HN discussion: https://news.ycombinator.com/item?id=47674749

## Overview

Monarch is the local-model training and inference track inside Bastion. The first result is a 25.6M parameter byte-level Rust language model trained from scratch on a 173.5M byte corpus, using a novel HybridAttention architecture with custom Triton kernels.

## Model

| Setting | Value |
|---------|-------|
| Parameters | 25.6M |
| Vocabulary | Byte-level (256) |
| Context length | 512 |
| Layers | 8 |
| Heads | 8 |
| Embedding dim | 512 |
| Positional embeddings | Learned (tied with LM head) |

Training ran for 30k steps on a single RTX 4060 Ti 8GB.  
Final train loss: 0.5834 · Val loss: 0.8217 · Perplexity: 2.15

## Architecture: HybridAttention

Replaces standard full attention with two parallel paths combined via a learned per-head gate:

**Local windowed attention (O(n·W))**  
Queries attend only to keys within a fixed window. Implemented as a custom Triton kernel with online softmax. During inference uses circular KV buffers to avoid recomputation.

**GRU recurrent path (O(n·D))**  
A gated recurrent unit carries compressed long-range state across the sequence without quadratic cost.

**Learned gate**  
`y = α · local_out + (1-α) · rnn_out`  
Gate bias initialized to favor local attention early in training, shifting per-head as gradients learn.

## KV Cache

Two-tier paging system:

- **Hot tier** — recent tokens in VRAM at full precision (fp32), circular buffer
- **Cold tier** — older tokens compressed to 8-bit magnitude + angle (polar form)
- **Selective promotion** — cold blocks promoted back to fp32 on attention score threshold

This changes effective complexity from O(n²) to near-linear for typical inference workloads.

## Benchmark

| Mode | Time | Speed |
|------|------|-------|
| Full attention O(n²) | 17.96s | 5.6 tok/s |
| HybridAttention O(n·W + n·D) | 0.35s | 286.6 tok/s |

**51x speedup** with no visible quality loss on a consumer GPU.

## Corpus

Assembled at [Sisyphus](https://codeberg.org/JohannaJuntos/Sisyphus).

Started with 31MB from rustc, cargo, rust-analyzer, tokio, serde, ripgrep, clap, and axum.  
Expanded to 173.5MB by cloning the top 500 crates (461 successful). Corpus expansion had more impact on quality than any architectural change.

## Next Steps

- Ablations: hybrid vs local-only vs recurrent-only attention
- Evaluate checkpoint at step 18.5k vs final model
- Syntax-level validation: parse and compile generated code
- Scale context from 512 to 2048
- Evaluate BPE vs byte-level at larger scale
- Scale to 1B parameter general model
