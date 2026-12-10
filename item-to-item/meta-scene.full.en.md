# Meta: injecting collaborative signal into a multimodal LLM encoder; I2I retrieval lifts overall watch time +3.6%

> [中文版](meta-scene.md)

### Paper: Learning Semantic and Co-engagement Aware Embedding for Item-to-Item Recommendation
### Link: https://arxiv.org/abs/2612.10396
### Company: Meta
### Idea: multimodal LLM embeddings, co-engagement contrastive learning, reasoning as an auxiliary task
### Area: i2i, retrieval, LLM4Rec

## Overview:
This paper uses the short videos a user recently engaged with as seeds, runs ANN search with their embeddings, and retrieves similar videos. Each video's embedding is produced by a multimodal LLM (Qwen3-VL-2B), and the first 128 dimensions are written to the feature store.

To make the LLM's embeddings useful, it has to be fine-tuned on user behavior. Besides the usual contrastive learning (pulling the vectors of two videos watched by the same people closer together), an auxiliary task is added. The model is shown two videos and asked to first say what each one is about, then analyze whether the same people will watch them and why, and finally give a conclusion.

Why add reasoning? When two videos are watched by the same people, the reason is often not their content. For example, a kid's-room makeover and a pregnancy reveal have unrelated content, but both are watched by young parents. With contrastive learning alone, the model only knows that the two should be close, not why, and on combinations it has not seen (such as new videos) it falls back to content similarity.

For the LLM to understand this kind of relationship, the collaborative signal has to be taught to it. The approach: give two videos together with the answer to "will the same people watch them" to a larger multimodal LLM (Qwen3-VL-8B) and have it write the reason; then train the 2B multimodal LLM above on these reasons; after that, let the 2B model write on its own and keep training it based on whether its conclusion is right.

The sections below cover data preparation and the training process.

### Data preparation
All data comes from the same engagement logs, processed into two sample sets: positive pairs for contrastive learning, and reasoning samples for the auxiliary task (which add negative pairs and reasoning written by the larger model).

#### Positive pairs for contrastive learning
* **Find co-engagement.** Take one month of short-video logs and keep each user's 200 most recently engaged videos (a share, a click into the creator's profile, a comment, a save or a like all count as engagement). Any two videos engaged by the same user form a candidate pair (the same co-occurrence ItemCF counts, unordered).
* **Filter.** Keep only pairs in the same language, from different creators, with at least 5 common engaged users.
* **Score.** Compute the number of common viewers chance alone would predict, viewers of A × (viewers of B ÷ total users), divide the actual number of people who watched both by it, take the log, and normalize to -1 to 1 (1 means the two audiences fully overlap, 0 means pure coincidence, -1 means nobody ever watched both).
* **Discount the score.** Multiply by a shrinkage factor, common users ÷ (common users + 30): 5 common users keep only 0.14, 30 keep half.
* **Keep high-scoring pairs.** Pairs scoring above 0.05 are kept, about 6 billion. Train and eval sets are split by a hash of the video IDs.

**Example.** Say there are 1 million users. Two viral videos each have 100,000 viewers and 10,000 people watched both, but chance alone predicts 100,000 × 100,000 ÷ 1,000,000 = 10,000, so the score before the discount is 0 and the pair is dropped. Two niche videos each have 1,000 viewers and only 100 people watched both, but chance predicts just 1, so that is 100 times more; the score before the discount is 0.5, 0.38 after, and the pair is kept. Two very obscure videos each have 50 viewers and 5 people watched both, 2,000 times what chance predicts; the score before the discount is even higher at 0.62, but only 0.09 after.

**Why score this way.**
* **Compare with chance instead of counting common viewers.** Two viral videos may be watched together by many people just because both are popular. If watching A and watching B were unrelated, the share of A's viewers who watch B would equal the share of all users who watch B; that is where the chance-predicted count above comes from. If the actual count is about the same, it is coincidence and the score is near 0, so popular videos get no advantage just because everyone watches them.
* **Take the log.** The ratio is multiplicative, so twice as many and half as many are 2 and 0.5, which are not symmetric. After the log they become +0.69 and -0.69, symmetric, and coincidence (1x) lands exactly on 0.
* **Normalize.** The maximum of the raw score (the score after the log) differs from pair to pair: the more obscure the pair, the higher its maximum, so with two audiences fully overlapping in both cases, an obscure pair scores far higher than a popular one. So the raw score is divided by its maximum (the score if only the people who watched both had watched A and B), turning it into a fraction of the maximum. Full overlap is 1 for every pair, so one threshold works for obscure and popular pairs alike.
* **Discount.** With very few common users, a handful of people happening to watch both makes the ratio large (the very obscure pair in the example), so it has to be pulled down.

#### Reasoning samples
A larger multimodal LLM (Qwen3-VL-8B) is used to write reasoning for the auxiliary task to imitate.

Specifically, take 20 million video pairs: half are positive pairs that the same people will watch, half are negative pairs they will not. Each sample is a pair of videos plus a yes/no label (the true label). Give the two videos and the true label to the larger model, and have it first describe each video, then analyze what makes them attract or not attract the same people, and finally give a conclusion.

About 12 million remain after quality filtering. In each sample, the input is the video pair (without the label), and the SFT target output is the written reasoning.

### Training
![pic](../imgs/meta-scene.png)

(Video A and B go into the same multimodal LLM. The upper branch outputs an embedding and is trained with contrastive learning. The lower branch writes reasoning and is trained as the auxiliary task. Reasoning is used only in training; serving takes only the embedding to ANN.)

One multimodal LLM (Qwen3-VL-2B with LoRA) does two jobs; only the way it is run and where the result is read differ. Every video input is the same: 4 uniformly sampled frames plus the caption, on-screen text (OCR) and speech transcript (ASR). The two tasks share the same parameters, and their losses are summed with a weight and update them together, so the upper and lower branches in the figure are really two uses of one model.

#### Main task: contrastive learning
The main task is producing the embedding. The input is one video; the whole sequence goes through one forward pass, and the hidden state at the last position of the last layer is the embedding, which is what serving uses. This path does not go through the output vocabulary layer (LM head) and generates no text.

In-batch contrastive learning runs on the prepared positive pairs. The two videos in a pair are each other's positive, and every other video in the batch is a negative. InfoNCE is computed in both directions (A to B and B to A) and averaged, and batches are gathered across GPUs to get more negatives. In addition, prefixes of 128, 256, up to 2048 dimensions all compute this loss at once (Matryoshka representation learning), so one model can be truncated to whatever dimension is needed. Serving uses the first 128 dimensions.

#### Auxiliary task: reasoning about whether two videos are watched together
The auxiliary task is writing reasoning, used only during training. What the model should learn: given two videos plus an instruction (describe both videos, analyze whether the same people will watch them, give a conclusion), write a piece of reasoning whose last sentence is "So, yes / So, no". Following the standard LLM post-training recipe, it has two stages in sequence, and they differ in where the reasoning comes from. In SFT the reasoning was written by the larger model and the model learns from it without generating anything itself; in GRPO the model writes the reasoning itself on the spot, and it is scored by whether the conclusion is right.

* **First, imitate the larger model's reasoning (SFT).** SFT on the prepared reasoning samples. Each sequence has two parts: (1) the two videos plus the instruction, and (2) the reason plus conclusion written by the larger model. Part (2) is the label, and the loss is computed only on each of its tokens, so the model learns to write (2) given (1). Unlike the larger model that wrote the reasoning, the input carries no yes/no label; the model has to see the conclusion from the two videos itself.
* **Then align with real behavior using GRPO.** Training continues from the SFT-trained model, and the video pairs are the yes/no-labeled pairs from data preparation. For each pair the model writes 8 reasoning traces on its own, token by token. The conclusion is read from the "So, yes / So, no" at the end of each, and a match with the true label gets a positive reward. Extra rewards for well-formed output and complete reasoning keep the model from guessing the conclusion without writing a reason (the paper does not give how these are weighted). Among the 8 traces, those scoring above the average of these 8 become more likely and those below become less likely, and a KL constraint keeps the model from drifting too far from the SFT model.

**Why this helps the embedding.** The gradient from writing reasoning also updates the shared parameters. To get the reasoning right, the model has to learn to recognize cues like creator, audience and style from frames and text. The same parameters produce the embedding, so these cues end up in the vector. In effect, the reasons behind the collaborative signal are injected into the content encoder. Reasoning learned only from SFT is capped by the larger model's ability; GRPO uses real co-engagement as the standard and can learn reasons the larger model would not come up with.

### How it differs from RLEF
The idea is close to [RLEF](./meta-rlef.full.en.md), also from Meta: both train an LLM with collaborative signal. They differ in three ways.
* First, what the LLM's text is for. In RLEF the profile it writes is the product, which gets embedded and used for retrieval; here the reasoning is thrown away after training and is only a training device.
* Second, how the reward is computed. RLEF looks at how high the target apps rank in the retrieval results (DCG), aiming directly at retrieval; here only whether the yes/no conclusion is right counts, one step removed from retrieval.
* Third, where the collaborative signal goes. In RLEF it goes into the text the LLM writes, and the encoder stays frozen; here it goes into the LLM's own parameters, and the embedding comes from this same LLM. In short, RLEF trains the LLM to write good query text, while this paper trains the LLM itself into a good encoder.

### A/B
The treatment arm only swapped the existing I2I embedding model (the item tower of a U2I two-tower model) for this paper's model. All other retrieval sources and ranking stayed the same. The test ran 6 days.
* **On impressions from this I2I source.** Watch time +31.5%, complete watches +85.0%, skips -14.1%, likes +10.4%, follows +10.2%, reshares +27.1%.
* **Overall.** Watch time +3.6%, complete watches +9.1%, skips -2.5%, likes +2.5%, follows +2.2%, reshares +4.4%.

## Takeaways:
* To get collaborative signal into a content embedding, contrastive learning on co-engagement pairs is not the only option: you can also have the same model explain "why these get watched together", and pay for the reasoning only at training time.
* The LLM does make up reasons, but judging from the experimental results, inferring reasons does more good than harm and improves the embedding.

## My view

## Open questions
* How are the training negative pairs sampled? The paper does not say; it only describes the eval-set negatives (similar popularity, same language, different creators, no historical co-engagement).
* How exactly is the joint training done?

## Credibility: production

## Recommendation: practical value

## Further reading:
* [Snap ads I2I retrieval: one multimodal LLM embedding replaces two encoders, CVR +1.9%](./snap-camie.full.en.md)
* [Meta: injecting collaborative signal into LLM text retrieval, ads metric +2.8%](./meta-rlef.full.en.md)
