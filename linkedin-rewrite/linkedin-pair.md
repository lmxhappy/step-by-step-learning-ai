![配图](../imgs/linkedin-pair.png)

---

LinkedIn, people recommendation: no new technique. Swapping a platform-wide member embedding for one trained on this surface's own clicks bought CTR +7.5% and Premium retention +2.1%.

PAIR: Preference-Aligned Intent Retrieval for Premium People Recommendation at LinkedIn
arxiv.org/abs/2610.30941

The surface recommends members to paying Premium users. PAIR is plain embedding retrieval: an LLM profile tower, a weighted average over recent clicks, cosine similarity. As checks for your own retriever:

1. Is your embedding borrowed from the platform? The baseline was LinkedIn's general member embedding, trained jointly on many products' engagement objectives, never tuned for this surface. They fine-tuned a 0.6B LLM embedding model (profile text in, 1024 dims) on this surface's click data. Against the general embedding as control: CTR +7.5%, Premium retention +2.1%.

2. Are you recommending "similar" when users click something else? The old logic was profile similarity; PAIR learns whom the user actually clicks.

3. Can your user vector update without re-running the big model? The intent vector is a weighted average of the profile vectors of the last 10 people clicked. Weights come from a learned vector plus learned position embeddings, softmaxed. The weights never look at the user, so a new click means re-weighting on CPU, no LLM call. User vector = norm(profile + γ x intent), each normalized first, γ learned.

4. Where do your negatives come from? Each clicked candidate gets 3 negatives: exposed-but-unclicked people from the same session first, topped up with random active Premium members. Multi-negative contrastive loss on cosine, temperature 0.02.

5. Do you need a separate small model for cheaper serving? Matryoshka training sums the loss over the first 200, 256 and 512 dims plus the full 1024, so a 256-dim slice can be served without a second model (this surface keeps 1024).

Two judgments.
The real increment is the problem definition, click preference instead of profile similarity, and getting it shipped. On a surface people pay for, a model tuned for that surface is almost always worth the work over a general one.
The paper frames professional ties as complementary: a job-seeking engineer wants recruiters, not another engineer. Nothing in the model targets that; it learns who gets clicked, and the paper shows no evidence the results are complementary. Worth measuring. Also, the module sits on a profile page, yet the query is the viewer, so it is really U2I. Adding the profile being viewed as an input, I2I-style, looks like a natural next step.

Full breakdown:
https://github.com/lmxhappy/step-by-step-learning-ai/blob/main/deep-retrieval/linkedin-pair.full.en.md

Part of my open-source notes: 300+ search/ads/recsys paper breakdowns by topic, each with the online A/B results and a critique. A ⭐ helps others find it: github.com/lmxhappy/step-by-step-learning-ai

#RecommenderSystems #LinkedIn #EmbeddingRetrieval
