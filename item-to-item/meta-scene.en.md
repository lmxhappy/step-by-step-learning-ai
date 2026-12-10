![配图](../imgs/meta-scene.png)

---

Meta, short-video I2I: the embedding model also learns to write why two videos share an audience, but only at training time. Swapping just one retrieval source's embedding: overall watch time +3.6%, zero serving overhead.

Learning Semantic and Co-engagement Aware Embedding for Item-to-Item Recommendation (KDD'27)
arxiv.org/abs/2612.10396

Setting: seeds are a user's recent videos, neighbors come from ANN, fresh uploads benefit most. One Qwen3-VL-2B (LoRA) has two heads on shared weights: last-token embedding for one video, text generation for a pair. As checks for your own content-based I2I tower:

1. Co-engagement labels say "close", never "why". A kid's-room makeover and a pregnancy reveal share no content but share young parents. Trained only on pairs, the model memorizes seen combinations and falls back to content similarity on new ones. Make it explain the pair, and it has to learn creator, audience and style cues, which then flow into the embedding through the shared weights.

2. Mine pairs with shrunk PMI. Self-join each user's last 200 engaged videos; keep same language, different creators, ≥5 common users. Score = NPMI × common/(common+30), so popular videos get no free ride and thin pairs are discounted. Keep > 0.05: ~6B pairs.

3. Distill, then RL. A larger model (Qwen3-VL-8B) is shown the true label and writes a rationale for 20M balanced pairs; ~12M survive filtering. The 2B model learns them by SFT without seeing the label, then GRPO: 8 traces per pair, reward = conclusion matches real co-engagement, plus format/completeness rewards so it can't just guess yes/no.

4. The reason's content is what helps. Offline, predicting the label with no reason, or giving generic "similar content" reasons, both lost to co-engagement reasons.

5. Train wide, serve narrow. Matryoshka loss over 128 to 2048 dims; serving keeps 128, embedded on upload, usable by ANN right away.

A/B (6 days, only the I2I embedding swapped; baseline is the item tower of a U2I two-tower):
- This source's impressions: watch time +31.5%, complete watches +85.0%, skips -14.1%
- Overall: watch time +3.6%, complete watches +9.1%, skips -2.5%

What I'd take away:
- Pairwise reasoning as a training-only auxiliary task is a cheap way to push collaborative signal into a content encoder.
- One caveat: online compares the full method with the old item tower. Offline cold-start recall at P70 goes 0.010 (old) → 0.045 (LLM, contrastive only) → 0.075 (+ reasoning), so part of the online gain is the switch to an MLLM, and a contrastive-only online arm is missing.

Full breakdown:
https://github.com/lmxhappy/step-by-step-learning-ai/blob/main/item-to-item/meta-scene.full.en.md

Part of my open-source notes: 300+ search/ads/recsys papers by topic, each with online A/B results and critique. A ⭐ helps others find it:
https://github.com/lmxhappy/step-by-step-learning-ai

#RecommenderSystems #Retrieval #MultimodalLLM #Meta
