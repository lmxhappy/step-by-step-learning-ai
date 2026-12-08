![配图](../imgs/meta-rlef.png)

---

Meta, App Ads retrieval: collaborative signal injected into a purely text-based retriever, with the encoder and the index untouched. Only the LLM that writes item profiles is trained, scored by where users' real next apps rank. Topline +2.79% on top of the first launch.

RLEF: Reinforcement Learning from Ecosystem Feedback for LLM-Powered Industrial Retrieval
arxiv.org/abs/2612.03359

Setting: app-to-app retrieval. Apps a user recently engaged with are anchors. An LLM rewrites each anchor's store description into a 3-bullet profile, a frozen encoder (DRAMA) embeds it, and nearest neighbors come from the ad candidate index. All offline; serving reads stored candidates. As checks for your own LLM-in-the-loop retrieval:

1. Your frozen retriever is the reward model. If the LLM's text ends up in vector search, score it by replaying the production path: embed, rank against the serving index, see where the targets land. No reward model, no labels.

2. Targets are ordered co-occurrence. For anchor A: users who used A in an earlier window, and which apps they later converted on or engaged with. Ad-attributed conversions alone are sparse and only cover apps already shown, so add off-ad engagement. Dedupe per day, weight by event type, normalize per user, sum, keep the top 50.

3. Reward rank, not cosine. Base profiles already have high cosine to targets, so samples barely separate, and cosine never says the targets beat their neighbors. DCG over target ranks does: near-miss non-targets push targets down, hard negatives for free. Swapping DCG for cosine lost ~2/3 of the gain; LLM-judge rewards recovered at most ~1/4.

4. SFT is a warm start, RL does the work. SFT: a larger LLM writes 8 profiles per anchor for 1,000 anchors; keep the 3 most diverse of the top 5 by DCG, loss only on profile tokens. GRPO: tens of thousands of anchors, 8 fresh samples each, reward minus group mean with no std division (Dr. GRPO). Dropping SFT moved final recall within noise.

5. Rewrite only the query side. Candidates keep raw descriptions, so the shared index never changes.

A/B (14 days each): launching the path with an untrained LLM, topline +2.1%, CVR +1.0%. Swapping in the trained LLM, a further +2.79%, CVR +0.8%.

What I'd take away:
- Score LLM text with co-occurrence, train on that score, and a text-only retriever picks up collaborative signal. At serving time the LLM still needs nothing but a store description.
- One caveat: launch 2 also shipped an "updated candidate ordering" the paper doesn't describe, so the 2.79% isn't cleanly the LLM's.

Full breakdown:
https://github.com/lmxhappy/step-by-step-learning-ai/blob/main/item-to-item/meta-rlef.full.en.md

Part of my open-source notes: 300+ search/ads/recsys papers by topic, each with online A/B results and critique. A ⭐ helps others find it:
https://github.com/lmxhappy/step-by-step-learning-ai

#RecommenderSystems #LLM #Retrieval #Ads #Meta #RLEF
