# Pinterest: no retraining, an LLM agent edits the production model's weights directly; two-tower retrieval recall@10 +15 points

> [中文版](pinterest-weight-coding.md)

### Paper: Weight Coding: Evolving Web-Scale Recommenders through Direct Weight Edits with LLM Agents
### Link: https://arxiv.org/abs/2611.29613
### Company: Pinterest
### Idea: weight editing, bias correction, gradient-free search, LLM agent
### Area: auto-research

## Overview:
For one two-tower retrieval source in Pinterest's related-image recommendation, the paper has an LLM agent read the model and then directly change parameter values, checking each change with forward passes only against the evaluation metric used in production. Concretely, each round the agent tries edits one by one on one part of the data, re-checks them on a second part and keeps only stable edits, then forms hypotheses from them to edit parameters or search values, and finally hands over candidate edited models; engineers decide whether they ship.

**Query tower**
A two-tower retriever ranks candidate Pins by cosine similarity. The item tower computes candidate vectors offline; the query tower encodes the user, the current image and context online. Only the query tower is edited. From bottom to top it has three parts (see the right half of the figure below).
* **Input.** Features of the user, the current image, context and so on are encoded into 35 tokens.
* **DHEN.** A feature interaction module Meta proposed in 2022, stacked two layers deep here. Each layer runs several paths in parallel (attention, MLP, MaskNet, etc., plus a shortcut), sums them and applies LayerNorm. Layer 0's shortcut is a linear mixing matrix that mixes the 35 tokens into 16; layer 1's shortcut passes its input straight through.
* **Output heads.** Three heads share one bias; online retrieval uses only one of them (the retrieval head).

![pic](../imgs/pinterest-weight-coding-dhen.png)

(Left: the two towers. Right: the query tower's DHEN expanded. Markers 1–5 are the edit sites used in the paper: 1 LayerNorm gain γ, 2 offset, 3 branches, 4 the layer-0 matrix mixing 35 tokens into 16, 5 the steering direction added to the output head's bias.)

**Edits that worked:**
#### (1) LayerNorm and shared offsets (sites ①②)
After training, the gain γ of the LayerNorm at the end of each DHEN layer (after the sum) had dropped below its initial value of 1 (about 0.36 in layer 0, 0.23 in layer 1). Raising γ helps, and so does lowering layer 1's offset. Resetting layer 0's γ and layer 1's offset to their defaults (γ back to 1, offset back to 0; 128 values, no free parameter) gains 10.1 points.

#### (2) Adjusting branch weights (site ③)
Each layer sums its paths with equal weight and has no separate branch-weight parameter, so a branch's weight is adjusted by multiplying the weights of its final output projection by a factor (zeroing them removes the branch). Shrinking branch contributions and enlarging the layer-0 shortcut both help. Removing all four branches, leaving only linear token mixing and LayerNorms, beats production on every held-out day, +6.1 on average. Under this metric, the trained branches make a net negative contribution.

#### (3) Searching mixing matrices (site ④)
The trained mixing matrices concentrate weight on a few tokens. Starting from the trained values, an evolution-strategy search runs over the 5 DHEN mixing matrices (④ is one of them). The searched matrices differ a lot from the originals, yet the overall magnitude of their values barely changes: the search does not scale the mixing up or down, it spreads weight from a few dominant tokens to the others.

#### (4) Correcting the output head (sites ②⑤)
Beyond DHEN, the output head can be edited on its own, in two ways. First, the three heads' shared bias is shifted a little toward fresh Pins (published within the last 28 days), so every query vector moves slightly closer to fresh Pins. Second, the retrieval head's weights mix in part of another head's weights. Only a few scalars change, and the gain is clear.

How the first correction works:
* **Compute the direction.** Item-tower vectors are all in the offline index, and each Pin's publish time is known. Average the vectors of fresh Pins and of older Pins, subtract, and normalize to a unit vector u, pointing from the center of older Pins to the center of fresh Pins.
* **Add it to the bias.** The shared bias is a vector b with the same dimension as the query vector; it becomes b + α·u, where α sets how far to shift.
* **Two more coefficients.** The edit also moves the bias away from the mean vector of older Pins and adds a constant shift, each with its own coefficient. The agent picks all of these coefficients by evaluation.

#### (5) Rebuilding from random
All parameters of the two DHEN layers are re-initialized randomly while the rest keeps its trained weights, and only the mixing matrices and the three LayerNorms are searched. In other words, apart from the searched mixing matrices and LayerNorms, every other DHEN parameter (the millions of weights in the attention, MLP and MaskNet branches) stays at its random initial value.

## Takeaways:

## Caveats
* The paper calls it weight coding, but it makes targeted edits to already-trained weights, which is closer to weight editing.
* Resetting LayerNorms to defaults, weakening or even deleting branches, and rebuilding the whole interaction layer from random all improve the model. That points to a clear imbalance in the original model (γ squeezed far below 1, branches with net negative contribution). The result says less about how strong weight editing is than about how much room this baseline left. How much room remains in a model with better training settings and architecture is not tested; on PinRec and the ranker, the same kinds of edits do not hold.

## Credibility: production (online A/B with about 10M users per arm for about a week, but it reports only metrics attributed to this retrieval source, with no site-wide metrics or significance tests)

## Recommendation level: practical value
