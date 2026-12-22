# Meta: reranking that scores each candidate conditioned on the items already picked, watch time +0.60%

> [中文版](meta-gcr.md)

### Paper: Generative Contextual Ranking: Request-Level Global Optimization of Recommendation Slates
### Link: https://arxiv.org/abs/2612.25623
### Company: Meta
### Idea: end-to-end
### Area: list-wise rerank

## Overview:
This paper reranks after the ranking stage. It takes the candidates the ranker sends and picks them one at a time; each pick is appended to the end of the list, and the remaining candidates are rescored, this time looking at what the list already contains. For example, if the list already has two food videos, the predicted watch time of the next food video goes down; a candidate that complements what came before goes up.

### Model architecture
![pic](../imgs/meta-gcr.en.png)

The encoder looks at the user; the decoder looks at the candidates and the list picked so far.
* **Encoder.** The user's behavior history (engaged items in time order, with their engagement signals) and the user-side features are concatenated into a token sequence and passed through a few HSTU self-attention layers to get the user representation.
* **Decoder.** Each candidate's representation goes through a few HSTU layers that do two kinds of attention. First, cross-attention to the encoder output, to see how well the candidate fits the user. Second, causal attention to the items placed before it in the list, to see whether it repeats or complements what has been picked. Compared with a regular HSTU ranker, only this second kind is new.
* **Prediction heads.** The decoder output feeds an MMoE, with one head per engagement task (watch time, reshare, follow, and so on).

### Training
A training sample is the set of items actually impressed in one request, in impression order. With teacher forcing (each position uses the items logged before it as its prefix) and a causal mask, all positions are computed in one forward pass. Each task first averages its loss over the samples that have its label, then the tasks are summed with weights, so a task's contribution does not depend on how many of its samples happen to be labeled.

At training time the prefix comes from the logs; at inference time it is whatever the model picked. The two differ (exposure bias). The paper argues the effect is limited (the candidates are a small set already filtered upstream, the target is to predict engagement rather than to reproduce the logged order, and the lists are short), but does not verify this with experiments.

### Inference
The upstream stage sends a batch of candidates, and a list has to be built from them. Each request first does a one-time preparation: the user behavior history and user-side features go through the encoder to produce the user representation, and every candidate cross-attends to that representation. Neither part depends on which items have been picked, so both are computed once, cached, and reused at every step.

* At the first step nothing has been picked yet. Every candidate goes through the prediction heads with only its cross-attention result and gets per-task predictions (watch time, reshare, follow, and so on). The policy layer combines them into one score (a value model weights the tasks, then diversity and product rules adjust the score, for example lowering it if the same creator already appeared, and setting it to negative infinity if a hard constraint is violated). The highest-scoring candidate becomes the first item in the list, is removed from the pool, and its keys and values go into the cache.
* At each later step, the remaining candidates do causal attention over the picked items. The keys and values of earlier items are already cached, so the only new computation is the remaining candidates attending to the item just picked. They then go through the prediction heads and the policy layer, the next item is picked and appended to the cache, and this repeats until the list is full.

Compared with training, the prefix changes from the logged impression order to the order the model itself picks, one forward pass becomes a step-by-step loop, and the candidates change from the few dozen impressed items to everything the upstream stage sent, shrinking as items are picked.

**Engineering.** The policy layer used to be a separate CPU service. It would have to be called once per pick, so a list of a given length needs that many round trips, which latency cannot afford. GCR rewrites it as GPU tensor operations (conditions become masks, rules become additions and multiplications on the score, no if-branches) and compiles it into the same serving graph as the decoder. Separately, picking one item at a time multiplies the cost by the list length, and a naive implementation has an order of magnitude less throughput than the production system. The paper wins it back with four techniques (the KV cache above; batching requests, flushed when the batch is full or a timeout hits; supporting only a few fixed list lengths, so the loop is unrolled into a fixed number of steps at compile time and each request takes the path for its length; and AOT compilation, where upper bounds on candidate count and rule size buy fixed-shape kernels). Together they raise throughput about 10x, matching the production reranker on the same GPUs.

### A/B
As the reranker: watch time +0.60%, view count +0.23%, reshares +2.84%, follows +4.85%.

## Takeaways:
* It replaces hand-written "adjust the score based on what's already picked" rules such as MMR with a learned model, without touching retrieval or ranking. That makes it a low-cost upgrade path for reranking.

## My view
* The paper calls it generative, but the model is a point-wise scorer conditioned on the picked items, and inference is greedy selection. That is not the same concept as generative recommendation (learning a probability distribution over item sequences).

## Credibility: production

## Recommendation: practical value
