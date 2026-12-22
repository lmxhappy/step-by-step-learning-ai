![pic](../imgs/meta-gcr.en.png)

---

Meta, a reranker that checks what's already in the feed before picking the next video: watch time +0.60%, follows +4.85%, on the same GPUs as the old reranker.

Generative Contextual Ranking: Request-Level Global Optimization of Recommendation Slates
arxiv.org/abs/2612.25623

The problem: a ranker scores every video as if it were alone. Two food videos back to back get the same scores as if they were 20 slots apart, so repetition and complementarity are left to hand-written rules downstream.

GCR builds the list one item at a time. After each pick, the remaining candidates are rescored with the picked items as context. Checks for your own reranker:

1. One extra attention is enough. Start from an HSTU-style ranker (candidates cross-attend to the user's history) and add causal attention from each candidate to the items placed before it. Features, MMoE heads and per-task losses stay as they are.

2. Train on impression logs in one pass. A sample is the items shown in one request, in display order. Teacher forcing plus a causal mask scores every slot in a single forward pass, each slot conditioned on what the user saw above it.

3. Cache everything that doesn't depend on the picks. The user encoder and each candidate's cross-attention run once per request. Each step only adds attention from the remaining candidates to the item just picked.

4. Move the policy layer into the model graph. The value model plus diversity/product rules used to be a CPU service, and calling it once per pick means one round trip per slot. Rewritten as GPU tensor ops: conditions become masks, rules become add/multiply on the score, hard constraints set it to -inf, no branches.

5. Win back throughput before you ship. Naive step-by-step selection had about an order of magnitude less throughput than prod. KV cache, request batching, a few fixed list lengths unrolled at compile time, and AOT compilation with bounded shapes: ~10x, parity on the same GPUs.

A/B, deployed as the reranker:
- watch time +0.60%, views +0.23%, reshares +2.84%, follows +4.85%

What I'd take away:
- It's a learned replacement for MMR-style "penalize what's already in the list" rules, and it doesn't touch retrieval or ranking. A cheap upgrade path.
- Despite the name, it isn't generative recommendation. The model is a pointwise scorer conditioned on the picked items, and the loop is greedy selection; the hard part is making that loop servable.
- Exposure bias (trained on logged prefixes, served on its own picks) is argued away in the paper, not measured.

Full breakdown:
https://github.com/lmxhappy/step-by-step-learning-ai/blob/main/reranking/meta-gcr.full.en.md

Part of my open-source notes: 300+ search/ads/recsys papers by topic, each with online A/B results and critique. A ⭐ helps others find it:
https://github.com/lmxhappy/step-by-step-learning-ai

#RecommenderSystems #Reranking #Ranking #Meta
