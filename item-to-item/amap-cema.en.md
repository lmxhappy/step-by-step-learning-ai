AMAP (Alibaba) local-life I2I: notes, POIs and products unified in one embedding space, so a note or a venue can both trigger note retrieval. Adding this one channel: card CTR +2.94%, feed DAU +2.39%, full production for three months.

CEMA: Cross-Entity Multimodal Alignment for Local-Life Note Retrieval at AMAP
arxiv.org/abs/2612.18101

Setting: homepage feeds need note-to-note and POI-to-note retrieval, but the entities look nothing alike. Notes are colloquial photo-and-text posts that omit venue names; POIs are structured fields with no narrative; products are concrete but sparse. A user reads a crispy egg flatbread note in Suqian, then clicks spicy soup and fried buns at another breakfast shop: same local-breakfast intent, zero lexical overlap, TF-IDF ranks it outside the top 100. As checks for your own cross-entity I2I:

1. Teach semantics generatively, align geometry behaviorally. Stage 1 SFTs Qwen3-VL on six tasks linking the entities: note→POI attributes, POI→note themes, note→Plus Code recovery, note→product, product→note, and picking the matching offering among same-venue candidates with rationale. Stage 2 contrastively aligns independent 512-d encodings on in-session click transitions. Stage 1 alone: Recall@10 0.40%→4.79%. Both stages: 57.09%.

2. Products as training-time bridges. They never trigger online, but dropping the Stage 1 product tasks (keeping product clicks in Stage 2) costs 2.69 NDCG@10 points on POI triggers. Auxiliary entity types can carry semantic signal even if they never serve.

3. Weight behavioral positives by proximity to the task. Successive note clicks weight 1.0; product clicks and POI navigation after a note weight 0.5. Only 26.7K groups from one day of logs.

4. Half the negatives from the same city and category. Local competition is within-city. All-random negatives drop note-trigger Recall@10 from 57.09% to 50.94%, and same-city POI NDCG@10 by 7.25 points. Denominator holds only the 4 explicit negatives, no in-batch items, so exclusion rules stay strict.

5. Serve the 2B, precompute everything. It trails the 8B by ~1 Recall@10 point. Daily incremental encoding of new/edited entities, offline HNSW top-100 neighbor lists in a KKV index, millisecond ID lookups, zero online inference.

A/B (5 days, 9% vs 9% homepage traffic, CEMA channel added on top of existing routes):
- Card PV CTR +2.94%, card UV CTR +2.25%, card clicks per user +2.51%, feed DAU +2.39%, all significant; impressions per user -0.42% (n.s.)
- CEMA exclusive impressions 3.68%, driving 5.14% of clicks at 3.53% CTR vs 2.53% overall; unseen-note share 96.5%→97.7%

What I'd take away:
- Cross-entity triggers are the extension: seed and candidate need not be the same item type, and auxiliary entities earn their keep in training only.
- One caveat: offline labels are subsequent clicks and training positives are click transitions, so the 57% vs ~15% offline gap over generic multimodal embeddings is partly home-field. The +2.94% A/B is the credible number.

Full breakdown:
https://github.com/lmxhappy/step-by-step-learning-ai/blob/main/item-to-item/amap-cema.full.en.md

Part of my open-source notes: 300+ search/ads/recsys papers by topic, each with online A/B results and critique. A ⭐ helps others find it:
https://github.com/lmxhappy/step-by-step-learning-ai

#RecommenderSystems #Retrieval #MultimodalLLM #Alibaba
