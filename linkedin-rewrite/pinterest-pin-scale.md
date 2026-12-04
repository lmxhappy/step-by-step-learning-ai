![配图](../imgs/pinterest-pin-scale/post-figure.png)

---

Pinterest, Semantic IDs for cold start: an image-text embedding filled 9.7% of its codebook. A user-item graph embedding filled 100% - and won on live traffic.

Pin-SCALE: Semantic Cascading and Alignment Learning for Engagement-Aware IDs in Cold-Start Recommendations (SIGIR '26)
doi.org/10.1145/3805712.3808507

Pinterest put item SIDs into a two-tower retriever, live on Closeup, Home Feed and Search, with each method compared in online A/B. (Fresh = newly published pins; repin = save.) Checks for your SID setup:

1. Ask what your quantizer eats. A content-only SID confuses "looks similar" with "gets the same reaction", and cold items suffer most. Pin-SCALE quantizes OmniSAGE, their GNN over the user-item graph, instead of a text LLM embedding or PinCLIP (image-text). Fresh impressions +1.72%. Price: SIDs drift as engagement shifts, so the quantizer needs retraining more often.

2. Check first-level codebook entropy before spending an A/B slot. Higher entropy tracked better online results. OmniSAGE: 10.93 of a max 11, 100% utilisation. PinCLIP fusion: 7.42, 9.7%. Low entropy: a few codes absorb most items, so a fresh item inherits an average over thousands.

3. Stop pooling SID tokens as an unordered set. RQ-VAE levels are ordered: level 1 explains the most variance, later ones refine. Mean pooling and n-gram hashing drop that order. Pin-SCALE fuses coarse to fine: raw content embedding plus the level-1 token, then one MLP per level folds in the next. SIDs sit in both towers on pin-to-pin Closeup, item tower only elsewhere.

4. Align an item with itself across towers. The same item through both towers is a positive pair. A pin with zero engagement still gets aligned if it is a candidate in one batch and a query in another. Top single win: sitewide fresh repins +3.67% on Closeup. Needs query and candidate of the same type; on user-to-item surfaces the loss cannot be built.

5. Use co-occurrence as free labels. Two queries sharing a candidate in a batch are positives, and so are two candidates sharing a query. That reaches cold items with no engagement of their own.

Also: Home Feed DAU +0.05%; Search and shopping gained on fresh long clicks and repins.

Two takeaways. Codebook entropy as an offline screen is the cheapest finding here; most teams still pick tokenizers on intuition. One caveat: most ablations are Closeup-only.

To push collaborative signal into SIDs, you can change what the quantizer eats or backprop the rec loss into the codebook. The first is far lighter and keeps the codebook frozen. Its cost, SID drift, is named but not quantified: measure it before you copy this.

Full breakdown:
https://github.com/lmxhappy/step-by-step-learning-ai/blob/main/sid/pinterest-pin-scale.full.en.md

Part of my open-source notes: 300+ search/ads/recsys paper breakdowns by topic, each with the online A/B results and a critique. A ⭐ helps others find it: github.com/lmxhappy/step-by-step-learning-ai

#Pinterest #RecommenderSystems #SemanticIDs
