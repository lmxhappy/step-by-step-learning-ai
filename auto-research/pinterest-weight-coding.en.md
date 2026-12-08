![配图](../imgs/pinterest-weight-coding-dhen.png)

---

Pinterest let an LLM agent edit a production two-tower's weights directly. No retraining. Resetting 128 LayerNorm values alone: recall@10 +10 points.

Weight Coding: Evolving Web-Scale Recommenders through Direct Weight Edits with LLM Agents
arxiv.org/abs/2611.29613

Target: a 147M-param two-tower retriever for related images. Architecture and serving stay fixed; the agent reads weights, forms a hypothesis, edits a few tensors and scores each edit with forward passes only. Best version: +15.0 recall@10 points (+24% relative) for about a quarter of the GPU hours of one fine-tune.

Query tower: 35 feature tokens, then a 2-layer DHEN (attention / MLP / MaskNet branches plus a shortcut, summed, then LayerNorm), then 3 heads sharing one bias. Checks you can run on your own tower:

1. Read your LayerNorm gains after training. Here γ ended at 0.36 and 0.23, far below its init of 1. Resetting layer-0 γ to 1 and layer-1's offset to 0 gave +10.1 points and even lowered the training loss. Retraining without weight decay on 1-D params kept γ near 1 but scored lower: not just weight decay.

2. Ablate branches by scaling their output projection. Deleting all four branches, keeping only linear token mixing and LayerNorms, beat production on every held-out day. The trained branches were net negative.

3. Look at token shares in linear mixing layers. The trained 35→16 mixing put most weight on a few tokens. An evolution-strategy search spread it out; overall magnitude barely moved.

4. Use the shared bias as a dial. u = mean(fresh Pin embeddings) − mean(older ones), normalized; b ← b + α·u. Each item p's score gains α·⟨u, p⟩, a query-independent fresh bonus. Fresh share of the top-10 rose monotonically with α, from 2% to 70%.

5. Try rebuilding from random. Re-initialize all 13.6M DHEN params, keep the rest, search only 2,448 mixing and LayerNorm values: still +9.8 over production, with every branch weight left random.

6. Audit your evaluator's tie-breaking. If ties count in the positive's favor, collapsing all item embeddings to one point inflates recall. They now place ties ahead of the positive. Search on dev days, drop edits whose sign flips on other days (23% of big ones did), decide only on held-out days.

Takeaways
- Edit 4 is the one to copy: a few scalars that push exposure toward fresh content, no retraining.
- Edits 1, 2, 3 and 5 are the surprise: changing the network directly still lifts the metric. The same edits did not carry over to Pinterest's generative retriever or ranker, so every model needs its own scan.
- "Weight coding" is really targeted editing of trained weights.

Full breakdown:
https://github.com/lmxhappy/step-by-step-learning-ai/blob/main/auto-research/pinterest-weight-coding.full.en.md

Part of my open-source notes: 300+ search/ads/recsys paper breakdowns by topic, each with the online A/B results and a critique. A ⭐ helps others find it: github.com/lmxhappy/step-by-step-learning-ai

#Pinterest #RecommenderSystems #LLMAgents
