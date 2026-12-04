![配图](../imgs/youtube-dual-sid/sidec.png)

---

YouTube, long-sequence models: content embeddings cost 200KB per training example, so they got cut. Logging Semantic IDs 50-100x smaller and rebuilding the embeddings on the accelerator brought them back.

Tokens are All You Need: Dual-purpose Semantic IDs for Achieving LLM-Level I/O Efficiency in Recommendation Systems (Google, RecSys 2026 industry track, best paper nominee)
https://arxiv.org/abs/2607.24865

Sequence items already log a Semantic ID, quantized from the content embedding: it already is a compressed code for the content. Don't pay the I/O twice. Checks for your own system:

1. Do the I/O math on your sequence features. History length 200, dimension 256: 51,200 floats per example, 200KB in FP32, times billions of examples: the bandwidth ceiling. What they did: log only the RQ-VAE tokens and inject the codebook into the model graph offline. The codebook scales with code vectors, not videos. Retrieval training throughput: 16.80 steps/sec with no content feature, 12.07 with raw embeddings, 15.41 with tokens plus decoder.

2. Ask whether your SID carries only identity. Theirs now does two jobs, separate parameters and losses. Collaborative path: each token is a categorical feature with a learnable embedding, trained by the main loss (who likes this video). Content path: the same tokens look up the codebook, and a lightweight decoder, SiDec, rebuilds the content vector under MSE (what the video is about). Retrieval Hit Rate@100: 0.2811 without content, 0.2844 with raw embeddings, 0.2910 with SiDec.

3. Look at the rows of your new items. A new video's collaborative embedding is still at initialization. The content path needs no history and has signal from upload. In A/B, gains landed disproportionately on new accounts and long-tail content.

4. Pick how tokens combine on the collaborative path. Unigram (cheapest, loses hierarchy), overlapping bigram, nested n-gram (one table per prefix length), or SentencePiece (learned segmentation). No global winner, but nested n-gram and SentencePiece suit cold start: shared prefixes let rare items borrow parameters from frequent ones.

A/B on YouTube ranking: sitewide satisfied engagement +0.09%, watch page +0.80%, home +0.08% to +0.22%. On retrieval: sitewide +0.06%, home +0.13%.

Two takeaways. Cost reduction first, quality second: not "how much AUC does it add" but "how cheap is it". If quality holds and cost drops sharply, that ships.

For the long tail, both paths beat "train the rare IDs longer", which fails when the samples are not there. Nested n-gram SIDs as collaborative features are worth trying in any SID-based system.

Full breakdown:
https://github.com/lmxhappy/step-by-step-learning-ai/blob/main/sid/youtube-dual-sid.full.en.md

Part of my open-source notes: 300+ search/ads/recsys paper breakdowns by topic, each with the online A/B results and a critique. A ⭐ helps others find it: github.com/lmxhappy/step-by-step-learning-ai

#YouTube #RecommenderSystems #SemanticID
