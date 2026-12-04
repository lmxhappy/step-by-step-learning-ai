![配图](../imgs/google-light-heads/ml-training-fleet-light-heads.png)

---

YouTube, adding one ranking target: training was never the slow part. Turning it into a config change cut the experiment cycle from 24 days to 11.

Lightweight Ranking Heads: Accelerating Multi-Task Experimentation in Production Recommender Systems
https://arxiv.org/abs/2609.25433

A new target stalls twice. On the model, its gradients reach the shared layers: the backbone has to retrain from scratch, and old tasks can regress from negative transfer. On the fleet, dozens of downstream models consuming the score each need code changes and retraining, a half-migrated state that drags on for months. The cost is the queue, not training.

Deployed in YouTube Home and Watch Next ranking. Checks for your own multi-task ranker:

1. Does a new head move your backbone? Theirs is a shallow tower beside the main heads, on the same shared representation, with a stop-gradient at the bottom. Backprop updates only the tower. No retraining from scratch, no negative transfer, existing task metrics unaffected.

2. Do your experimental heads carry state? These are not checkpointed, just re-initialized every run. No versions to manage. The cost: a metric dip at the start of each run that recovers within a few steps.

3. How many models must you edit to add one task? Task definitions (label, loss, activation, eval metric) live in a central config, decoupled from model code, so one new task is injected into 50+ experimenting models at once. Time to launch a joint experiment: 17 days to 5.

4. What happens when a head is missing in serving? Dynamic injection will break somewhere (config not propagated, stale slots, a missing head). Three guards: a per-head default at serving, an automatic quality gate before export for every served head, and a dashboard that flags outlier heads before rollout. Also: config is read once at training start and frozen, so an edit never changes a running job.

5. Which experiments never make your queue? One light head served only users paying for third-party channel subscriptions. Their engagement with that content: +13.83%. A slice that small never got scheduled under the old cycle.

Two takeaways.
The shallow tower gets the attention; the central config does most of the work. A light head alone saves single-model time; the fleet-wide wait, where most iteration time goes, is solved by externalizing task definitions. The real contribution is treating how experiments are organized as something to optimize.
Stop-gradient plus no persistence is a read-only probe on the backbone. Any shared-bottom multi-task ranker can adopt it, no YouTube scale needed.

Full breakdown:
https://github.com/lmxhappy/step-by-step-learning-ai/blob/main/ml-infra/google-light-heads.full.en.md

Part of my open-source notes: 300+ search/ads/recsys paper breakdowns by topic, each with the online A/B results and a critique. A ⭐ helps others find it: github.com/lmxhappy/step-by-step-learning-ai

#Google #YouTube #RecommenderSystems #MLOps
