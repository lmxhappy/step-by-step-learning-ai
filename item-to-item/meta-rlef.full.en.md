# Meta: RL-training the LLM that writes app profiles, with the live retriever's ranking as the reward; App Ads topline +2.79% on top

> [中文版](meta-rlef.md)

### Paper: RLEF: Reinforcement Learning from Ecosystem Feedback for LLM-Powered Industrial Retrieval
### Link: https://arxiv.org/abs/2612.03359
### Company: Meta
### Idea: downstream-feedback alignment
### Area: i2i, retrieval, LLM4Rec

## Overview:
This paper uses the apps a user recently engaged with as query anchors to recommend other apps to the user. Specifically, a post-trained LLM rewrites each anchor app's store description into a three-line "app profile", a frozen encoder embeds the profile into a vector, and nearest-neighbor search runs over the ad candidate index.

The paper's contribution is training this LLM so that the profiles it writes retrieve better. The score looks at how high the apps users later actually converted on or used are retrieved; the higher they rank, the higher the score. Training has two stages: first the score is used to pick a small set of high-scoring profiles from those written by a larger LLM, for SFT; then the LLM writes profiles itself on the spot, and with the score as the reward, reinforcement learning (GRPO) runs on a much larger sample set. The sections below cover the retrieval path (inference), data preparation and training, in that order.

### The retrieval path (inference)
* **Pick anchor apps.** Each app gets an affinity score from the user's engagement with it (stronger event types and more recent events score higher); high-scoring apps become query anchors. Note that an anchor app does not have to be in the ad candidate index; it only needs to work as a query.
* **Write the app profile.** The LLM reads the anchor app's name, category and store description and, following a fixed prompt, outputs three short lines covering core function, distinguishing features and use cases. For example, a fitness app whose store description says "book classes, view schedules, manage membership and payment information" gets the profile "fitness class booking and scheduling / membership and payment management / class schedules and availability".
* **Anchor encoding.** A frozen encoder (Meta's public DRAMA) embeds the profile into a query vector.
* **Candidate encoding.** Candidate apps are embedded with the same encoder from their raw store descriptions. These vectors stay fixed throughout training.
* **Retrieval.** Each candidate's score is the anchor app's affinity score times the cosine similarity between the anchor vector and the candidate vector. Results from multiple anchors are merged and the top ones are written to the candidate store.

All of the above runs offline and asynchronously. At request time, serving only reads the stored candidates and passes them to the existing targeting filters and ranking, so neither the LLM nor the encoder is on the request path. The affinity scores, encoder, candidate index and ranking are all pre-existing parts of the system; when this semantic-profile path first launched it used an LLM with no task-specific training, and that LLM is what this paper trains. After training, it is enough to regenerate the profiles of all anchor apps and rerun retrieval.

![pic](../imgs/meta-rlef.png)

(The top half is the retrieval path: only the LLM generator is trained, everything else is frozen. The bottom half is where the reward comes from: users' later conversions and engagement form the target apps (green dots); the embedded profile (blue dot) moves toward the targets and past the nearby non-target apps (grey dots), and the reward is computed from the targets' ranks.)

### Preparing data
This part trains no model. (1) computes a weighted list of target apps for each anchor app, (2) defines how to score a profile by the ranks of those target apps, and (3) uses that score to pick high-scoring profiles and turn them into profile samples.

#### (1) Computing the target app list
This step computes, for each anchor app, a list of the apps it should retrieve, each with a weight; the reward in (2) is computed against this list. For example, if many users of a fitness app later installed a yoga-class app and a fitness-tracker app, those two are targets of the fitness app, and the more users installed them, the higher their weights. In essence this is the collaborative signal common in I2I (ordered co-occurrence: A first, then B).
* **Find later behavior.** Take users who engaged with the anchor app in an earlier time window and look at which apps they later converted on or engaged with. This behavior comes from two sources: ad-attributed conversions, and policy-permitted engagement outside ads (for example, a user installing an app on their own without seeing an ad). The first source alone is too sparse and only covers apps that were advertised and shown.
* **Normalize per user.** Each user's events are deduplicated by day, given fixed event-type weights, and normalized within that user, so every user contributes equally.
* **Sum across users.** Weights are summed over all users, only the highest-weight targets are kept, and they are renormalized to sum to 1. Apps not in the ad candidate index, and the anchor app itself, are dropped.

**Example.** Suppose an install has weight 1 and an open has weight 0.5 (the paper does not disclose the actual values). After using the fitness app, user A installed a yoga app and opened a fitness-tracker app on three different days (multiple opens on the same day count once), so A's weights are yoga 1 and tracker 1.5, normalized to yoga 0.4 and tracker 0.6. User B later only installed the yoga app, normalized to yoga 1. Summed over the two users this is yoga 1.4 and tracker 0.6; renormalized, the fitness app's target list is yoga 0.7 and tracker 0.3.

#### (2) Defining the reward
This step defines how to score a profile that has already been written; it does not write profiles itself. The score measures how high the target apps from (1) rank in the retrieval results. A higher reward means that retrieving with this profile puts more of the apps users actually go on to install and use into the results, and puts them higher.
* **Rank.** Embed the profile, compute cosine similarity to every app in the candidate index, and sort from high to low.
* **Compute DCG.** Each app in the target list contributes its weight divided by log2(rank + 1), so the lower it ranks the less it contributes; the sum of these contributions is the DCG, and non-target apps are not counted.
* **Standardize.** Divide by a fixed standard deviation (estimated once before training by having the LLM, before any training, write a profile for each of 256 apps and computing their DCG; it never changes afterwards), then clip large values, so DCG and the format penalties below are on the same scale.
* **Format penalties.** If the anchor profile written by the LLM has repeated phrases, exceeds the word cap, or has other than three lines, each costs some points, purely to keep length and format in check.

**Example.** The fitness app's targets are yoga 0.7 and tracker 0.3. A profile that puts yoga at rank 1 and the tracker at rank 3 gets DCG 0.7/1 + 0.3/2 = 0.85; a profile that puts them at ranks 7 and 15 gets only 0.7/3 + 0.3/4 ≈ 0.31.

**Why not just use cosine.** Profiles from the untrained LLM already have high cosine to the target apps, so different profiles barely separate. More importantly, cosine only says the profile is close to the targets, not that the targets rank ahead of the competing apps around them, and retrieval only cares about the ordering. With a rank-based score, non-target apps sitting close to the profile push targets down, so hard negatives come built in, with no separate sampling.

#### (3) Building the profile samples
This step borrows a **larger** open-weight LLM to write profiles, uses the score from (2) to pick the high-scoring ones, and turns them into "store information → profile" samples. These samples are used only in the first stage of training.
* **Write profiles.** Pick 1,000 anchor apps (disjoint from the anchors used later for training and evaluation). For each one, the larger LLM reads its own name, category and store description and writes 8 profiles of it.
* **Select by DCG.** Each profile gets a DCG from (2), computed against that anchor's target list from (1). For each anchor, the 5 highest-scoring profiles are kept, and from those the 3 farthest apart in embedding space are chosen for diversity. 1,000 anchors × 3 profiles gives 3,000 samples. In each sample, the input is the anchor's store information and the label is one of the kept profiles.

### Training
Two stages, run one after the other. (1) first does SFT on the prepared profile samples; (2) then starts from the SFT result and does RL with the target app lists and the reward from Preparing data.

#### (1) SFT the LLM
Fine-tune the LLM being trained on the prepared profile samples, giving the starting point for (2).
* **Fine-tune.** During training, "prompt + store information + profile" is concatenated into one sequence and the model predicts each next token. It predicts at the prompt, the store information and the profile alike, but the loss is computed only on the profile. In other words, every token of the profile is a label, scored with cross-entropy. Three points in detail.
    * Prediction happens everywhere in the forward pass. The whole sequence goes in at once and every position outputs a probability for "what the next token is", prompt and store-information positions included. That is how a Transformer works; it cannot predict at only some positions.
    * The earlier part is masked out when computing the loss. Predictions at the prompt and store-information positions are discarded and contribute no loss; only the positions predicting profile tokens enter the cross-entropy. The paper calls this completion-only loss: everything before the profile (prompt and store information) is masked out.
    * In effect, the model only learns to write profiles. The earlier positions get no gradient, so the model is not trained to memorize the prompt or restate the store information. The paper's reason is that the prompt is identical across samples and takes up about 97% of the sequence, so without masking most of the gradient would go into memorizing the prompt.

In addition, the DCG score does not enter the loss; it only decides which profiles get to be labels.

#### (2) GRPO
Training continues from the LLM fine-tuned in (1). This step does not use the profile samples; profiles are written by the model on the spot and rewards are computed on the spot.
* **Within-group comparison.** Each step draws a batch from a pool of tens of thousands of anchor apps. For each anchor the current LLM samples 8 profiles on the spot, each is scored against that anchor's target list with the reward defined under Preparing data, and the mean of those 8 is subtracted to give the advantage. For profiles better than the average, the model's probability of writing them is raised, and for worse ones it is lowered, with a KL term keeping the model close to the SFT starting point.
* **No division by the within-group standard deviation (Dr. GRPO).** Standard GRPO also divides by the standard deviation of rewards within the group. Different anchors have different targets and competitors, so their reward spread differs to begin with; dividing would amplify tiny differences in low-spread groups into strong signals, so only the mean is subtracted.

### A/B
* The first launch added this semantic-profile retrieval path with an untrained LLM: App Ads topline metric +2.1%, conversion rate +1.0%.
* The second launch swapped in the trained LLM and at the same time changed how retrieved candidates are ordered (the paper does not say what changed), adding a further +2.79% on the topline metric and +0.8% on conversion rate on top of the first launch.

## Takeaways:
* The core idea of this paper: score the profiles the LLM writes by collaborative co-occurrence, then train the LLM with that score, which in effect injects the collaborative signal into a purely text-based retriever.

## My view
* The second launch shipped the RLEF-trained LLM together with an updated candidate ordering, and the 2.79% is not split between the two.
* Keeping raw store descriptions on the candidate side avoids touching the shared index, at the cost of a text-style mismatch between query and candidate sides (retrieving directly with raw descriptions still has slightly higher MRR than the trained LLM).

## Credibility: production

## Recommendation: practical value

## Further reading:
* [Meta: LLM semantic retrieval solves the ad problem of "same ad, different fate"](../llm4rec/meta-llm-retrieval.full.en.md)
* [Meta DRAMA: training small dense retrievers with LLM data augmentation](../llm4rec/2025-02-26-meta-drama.full.en.md)
