![配图](../imgs/linkedin-transx.png)

---

LinkedIn, ultra-long user sequences: stop re-encoding history on every request. Each candidate reads 64 precomputed vectors, and CTR is +6.02% over the production HSTU-style model.

TransX Technical Report: Scaling Sequence Transduction for Recommendation
arxiv.org/abs/2610.20913

Long-sequence rankers re-encode the user's history online per request, so serving cost climbs with history length and model size. TransX computes everything candidate-independent before the request and stores it as KV; online, candidates only run cross-attention. Checks for your own sequence model:

1. Is your user side recomputed per request? HSTU shares it across candidates, but only within one request. TransX runs a 4-layer causal Transformer ahead of time, so one KV serves ~1,000 candidates per request and is reused across requests. The causal mask means appended events leave earlier outputs unchanged and reusable.

2. Does what a candidate reads grow with history? It shouldn't. Keep the last 32 encoder outputs; split older history into blocks (64 / 32 / 16 positions for heavy / medium / light users) and attention-pool each into one vector, up to 32. Memory: at most 64 vectors. Not "recent only": the encoder sees the full history (180 days, up to 8,192 tokens in training), so the last 32 outputs already carry older behavior. The encoder sets how far back you see; reads stay at 64.

3. In training, do you encode a user once per logged request? Each request sees a prefix of the same sequence. TransX packs the whole sequence into one unit, runs the encoder once, and each request takes the memory at its own cutoff. Adjacent blocks' pooled results merge directly, so older-block summaries for every cutoff come from one pass.

4. How big is your per-user KV? With grouped-query attention, 32 query heads share 4 sets of keys and values: 1/8 the storage and transfer of standard multi-head attention.

A/B vs production HSTU-style model, 20% traffic each, at least 7 days: CTR +6.02%, conversion +4.45%, DAU +0.26%. Heavy / medium / light users +6.2% / +6.0% / +5.5%; the gain held over five weeks.

Two takeaways. Precomputing the user side is not new; the compression layer is. One stored vector leaves the candidate nothing to pick from; storing the full sequence KV grows with history; a fixed small set of compressed vectors gets both.

The closest design I know, Kuaishou's UxSID, also compresses long history into a few offline vectors, but by interest rather than time, without encoding first, and moves candidate interaction offline via Semantic IDs.

Full breakdown:
https://github.com/lmxhappy/step-by-step-learning-ai/blob/main/behavior-sequence-modeling/ultra-long-behavior-sequence-modeling/linkedin-transx.full.en.md

Part of my open-source notes: 300+ search/ads/recsys paper breakdowns by topic, each with the online A/B results and a critique. A ⭐ helps others find it: github.com/lmxhappy/step-by-step-learning-ai

#RecommenderSystems #LinkedIn #RecSys
