# AMAP puts notes, POIs and products in one vector space; card CTR +2.94%

> [中文版](amap-cema.md)

### Paper: CEMA: Cross-Entity Multimodal Alignment for Local-Life Note Retrieval at AMAP
### Link: https://arxiv.org/abs/2612.18101
### Company: AMAP (Alibaba)
### Idea: cross-entity multimodal alignment, generative semantic adaptation, behavioral contrastive learning
### Area: i2i, retrieval, multimodal

## Overview:
AMAP's homepage feed mixes three kinds of entities: user-written photo-and-text notes, physical points of interest (POIs), and the products and services sold inside those venues. After a user reads a note, the system retrieves related notes (note-to-note). After a user interacts with a POI, it retrieves experience notes about that place (POI-to-note). Both are classic item-to-item retrieval: the seed is one item, the candidates are other items.

The difficulty is that the three entity types look nothing alike. Notes are colloquial photo-and-text posts that often omit the venue name and address. POIs are structured fields (name, category, address, tags) with no experiential narrative. Products are the most concrete but too sparse to serve as standalone triggers. The old routes each cover a slice: collaborative filtering needs co-clicks and fails on fresh or long-tail notes; same-venue rules cannot surface related experiences at other venues; lexical matching breaks on colloquial phrasing; generic multimodal embeddings understand image-text similarity, not that where to go, what to buy and what to read are facets of one local-life intent.

The paper gives a real example. A user viewed a note on crispy egg flatbread in Suqian, then clicked a note on spicy soup and fried buns at another breakfast shop in the same city. Dishes, images and venues are all disjoint, but both reflect a shared local-breakfast exploration intent. Character TF-IDF ranks the follow-up note outside the top 100 because the lexical overlap is negligible.

CEMA works in two stages. Stage 1 teaches a multimodal LLM the semantic relations among notes, POIs and products through six generative tasks. Stage 2 uses real click behavior in contrastive learning to project all three entity types into one shared 512-dimensional space. Serving runs no large model: daily offline encoding, precomputed neighbor lists, millisecond identifier lookups at request time.

### Unified serialization
All three entity types are serialized into the same multimodal prompt format: entity type, location code, and modality attributes. A note combines its linked venue's location code with user photos and text. A POI combines its location code with venue photos, name, category, region, address and tags. A product combines its venue's location code with product photos, name, category, description and venue name. Location is not handled by a dedicated coordinate encoder; geographic coordinates are converted to a plain-text Plus Code and placed in the prompt for the model to read.

Products never serve as triggers online. During training they act as bridges connecting note experiences to concrete consumption intents.

### Stage 1: six generative tasks
SFT on Qwen3-VL with roughly 260K instruction examples, all six tasks trained jointly, loss only on answer tokens, answers carrying rationales.

* **A, Note→POI.** Given a note and its location field, predict the linked venue's standard name, category and region.
* **C, POI→Note.** The reverse: given a POI, summarize the common themes across its linked notes. This lays the groundwork for POI-triggered note retrieval.
* **E, Note→Location.** Take notes with explicit place mentions, hide the structured location field, and recover the 6-character Plus Code prefix with supporting evidence from the note text.
* **B, Note→Product.** Infer product category, key features and usage scenarios from a note.
* **D, Product→Note.** Predict the note styles and venue contexts where a product or service applies.
* **F, Note↔Offerings.** Pick the matching product among several from the same venue, citing the note as evidence. The paper's example is an auto repair shop: the note describes unstable steering and vehicle drift that improved after service, and the candidates are wheel alignment, tire replacement and puncture repair. All candidates share one POI, so venue identity cannot decide; the model has to read the specific service.

Tasks A, C and E link notes with places. Tasks B and D link colloquial experiences with structured offerings. Task F forces fine distinctions within one venue.

**Why generative adaptation first, not contrastive learning directly.** Generative tasks can inspect a note jointly with candidates (task F), but online retrieval requires independent encoding and inner-product ranking. Content similarity also does not automatically match what users click next. So Stage 1 only instills cross-entity semantics into the backbone, and Stage 2 aligns the geometry with click behavior. The ablation confirms the division of labor: Stage 1 alone lifts full-catalog note-trigger Recall@10 from 0.40% to 4.79% (semantics in, but the 2,048-dimensional hidden states are not aligned with click transitions); adding Stage 2 jumps it to 57.09%.

### Stage 2: behavioral contrastive alignment
The encoder is initialized from the Stage 1 backbone. Each entity is fed in independently, the last valid token's hidden state is pooled, passed through a shared linear projection, and normalized into a 512-dimensional vector. Notes, POIs and products share the same parameters and projection head, landing in one space.

Positives come from three directed behavioral relations on the same device within a session, always anchored on a note:

* **Successive note clicks.** Two distinct notes clicked 1 second to 30 minutes apart, weight 1.0. This is the primary task, directly supervising note-to-note retrieval.
* **Subsequent product clicks.** A product at the same POI clicked 1 second to 10 minutes after the note, weight 0.5.
* **Subsequent POI navigation.** A navigation request to the note's POI in the same session, weight 0.5.

The latter two extend supervision toward what to buy and where to go, at half weight so they do not dominate.

Each group gets four explicit negatives of the same entity type as the positive: two sampled from the positive's city and broad category, two random. The anchor's POI, the positive's POI and POIs linked to the anchor are excluded. The paper shows a real training group: the anchor describes an artificial beach suitable for children and camping, the positive is a subsequently clicked note about riverside play and boating at the same scenic area, the city-and-category negatives cover a forest and a temple, and the random negatives cover a wig shop and local lodging.

The loss is weighted InfoNCE with temperature 0.07. The denominator contains only the four explicit negatives, no in-batch items, so the geographic, category and POI exclusion rules hold strictly. Training uses 26.7K behavioral groups built from one day of logs. Model scales tried: Qwen3-VL 2B, 4B and 8B, trained on 32 H20 GPUs.

**Why same-city, same-category negatives.** In local life, competition happens within a city and a category. With only random negatives, the model just learns to separate a beach from a wig shop, not two breakfast shops in the same city. Making all four negatives random drops full-catalog note-trigger Recall@10 from 57.09% to 50.94%. Even when retrieval is restricted to the trigger's city, note-trigger Recall@10 falls 6.39 points and POI-trigger NDCG@10 falls 7.25 points.

### Serving
Tens of millions of notes and POIs cannot be encoded online with a large model, so everything is offline. A daily pipeline encodes only newly published or edited notes and updated POIs; static vectors persist in distributed storage, so compute scales with catalog churn, not catalog size. Offline HNSW precomputes top-100 neighbor lists per trigger into a distributed KKV index keyed by trigger ID. At request time the engine reads recent note and POI IDs from user history, fetches candidate lists in milliseconds, then applies geographic filtering, exposure deduplication and multi-route merging before homepage ranking.

The deployed model is the 2B, not the 8B. It trails the 8B by only 1.31 Recall@10 points on note triggers and 0.82 on POI triggers, while daily encoding of tens of millions of entities costs far less.

### Offline results
Evaluation fixes a 3.03M-note catalog with 10,000 note triggers and 10,000 POI triggers, using subsequent note clicks over the next eight days as relevance labels, with exact ranking over full-catalog and same-city scopes.

* **Full catalog.** CEMA-2B reaches 57.09% note-trigger and 47.07% POI-trigger Recall@10, beating Qwen3-VL-Embedding-8B by over 38 and 19 points. POI-trigger NDCG@100 rises from 23.09% (Qwen3-VL-Embedding-2B) to 45.06%. CEMA-8B reaches 58.40% Recall@10 and 46.29% NDCG@100.
* **Same city.** CEMA-2B alone nearly doubles Swing's Recall@10. Co-click graphs struggle on sparse cross-venue paths; content-plus-behavior vectors fill the gap.
* **Fusion with Swing.** Equal-weight reciprocal rank fusion (k=60) over top-100 lists lifts note-trigger Recall@10 to 61.76% and POI-trigger Recall@100 to 63.58%. The two routes complement rather than replace each other.

The offline margins are suspiciously large. The baselines are generic multimodal embeddings never trained on AMAP behavior, while CEMA trains on in-distribution clicks and is evaluated on subsequent clicks, a home-field advantage. Read the offline numbers for direction; the A/B test is what counts.

### Ablations
* **Product tasks.** Keeping Stage 2 product clicks but dropping Stage 1 product tasks B, D and F lowers full-catalog POI-trigger NDCG@10 by 2.69 points and note-trigger by 0.86 points; same-city POI-trigger drops 2.82 points. Products genuinely act as semantic bridges, not just extra click data.
* **Navigation pairs.** Removing Stage 2 navigation positives cuts POI-trigger NDCG@10 by 0.45 points. Visit logs sharpen venue alignment.
* **Photos.** Perturbing only the trigger note's photos, holding text and location fixed: removing photos drops full-catalog Recall@10 by 5.70 points; swapping in photos from another note in the same city and category drops it 2.56 points; Recall@100 drops only 0.81 points. Photos mainly sharpen top-position intent ranking; coarse recall gets by on text and location.

### A/B test
Five days on the AMAP homepage, control and treatment each 9% of traffic, treatment adding the CEMA-2B channel on top of existing routes across discovery, same-city and nearby feeds.

* **Card PV CTR +2.94%, card UV CTR +2.25%, card clicks per user +2.51%, feed DAU +2.39%**, all statistically significant.
* Card impressions per user shifted -0.42%, nonsignificant. The gains come from relevance, not exposure load.
* Within treatment, CEMA contributed 3.68% of exclusive impressions but drove 5.14% of clicks, at 3.53% CTR versus 2.53% overall.
* Unseen-note impression share grew from 96.5% to 97.7% and unseen-POI share from 80.3% to 81.4%, while distinct second-level categories held at 4.54 versus 4.55. Cross-venue novelty expanded without narrowing topic breadth.

The channel has served full production traffic across discovery, same-city and nearby feeds on the AMAP homepage for three months.

## Takeaways:
* This paper extends I2I seeds beyond a single item type. Notes, POIs and products are not three kinds of items; they are three facets of one local-life intent. The trigger can be a note or a venue, and the candidates are notes either way. Any catalog with heterogeneous entities (local life, e-commerce, content communities) can borrow this frame.
* The two-stage division of labor is worth copying. Generative tasks teach the backbone the semantic relations among entities; contrastive learning aligns the vector geometry with click behavior. A generic multimodal embedding alone gets roughly 15% offline Recall@10; generative adaptation alone gets 4.79%; both together get 57%. Content semantics and behavioral alignment are both necessary. [Meta SCENE](./meta-scene.full.en.md) reaches the same conclusion from the other side: co-engagement contrastive learning plus a reasoning auxiliary task to push collaborative signal into a multimodal LLM. CEMA swaps reasoning for six cross-entity generative tasks and co-engagement for in-session click transitions. The difference: SCENE's seeds and candidates are the same item type (short videos), while CEMA's cross entity types, with products serving only as training-time bridges.
* Negative sampling is where local-life retrieval is won or lost. Half the negatives from the same city and category force the model to rank within the real competitive set. Vectors trained on random negatives look fine offline and return plausible-but-wrong neighbors in same-city serving.
* The training data is surprisingly small: 260K instruction examples for Stage 1, 26.7K behavioral groups from one day for Stage 2. The backbone's general ability carries most of the load; domain adaptation does not need massive samples. Good news for smaller teams.
* The serving shape is the plainest one there is: offline encoding, precomputed neighbor lists, ID lookups. No online inference, no real-time features. The engineering form of I2I retrieval has not changed in a decade; what changed is how the vectors are trained.

## My two cents
* Offline labels are subsequent clicks and training positives are click transitions, same distribution, so part of the 57% versus 15% gap is granted by the evaluation setup. The A/B lift of +2.94% is more credible, and matches the magnitude expected from adding one retrieval channel.
* Stage 2 uses only 26.7K groups from one day. The mix of note-to-note, product and navigation positives is not reported, and neither is whether the 1.0/0.5 weights were tuned or chosen by hand.
* Triggers are only notes and POIs. What to recommend after a search or a product click is out of scope. Products as triggers are the obvious next step.

## Questions
* How are the 260K Stage 1 examples split across the six tasks? How are task F candidate products sampled, and how many candidates?
* How many Plus Code characters go into the serialization? Task E recovers a 6-character prefix; what precision does the full location field carry?
* Are neighbor lists recomputed daily in full or only for changed triggers? Do new notes enter the lists the same day, and what is the cold-start delay?
* How much do CEMA candidates overlap with existing collaborative channels? Exclusive impressions are 3.68%, so most candidates overlap with old routes. Does the increment come from ranking position or from genuinely new candidates?

## Credibility: production

## Recommendation: practical value
