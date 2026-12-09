# LLM Lab

[![LLM Lab — Inside the language model](docs/assets/llm-lab-banner.svg)](https://llm.eoooio.chatgpt.site)

**[Start Module 1](https://llm.eoooio.chatgpt.site/#learn/tokenize)** · [Open the experiment bench](https://llm.eoooio.chatgpt.site/#experiments) · [Search the 82-term glossary](https://llm.eoooio.chatgpt.site/glossary.html)

Start with three words, *the moon rises*. By the final exam, you’ll train two tiny transformers, choose which checkpoint to keep, and defend that choice using evidence from your own run. The lab is public and runs in your browser. You can start anywhere, and your reflections, completed lessons, and assessment results stay in the browser you use.

Teaching a group? The [four-class teaching syllabus](docs/teaching-syllabus.md) pairs all eight hosted Lab modules with the Transformer Observatory and includes activities, exit questions, and a capstone assessment.

## The learning journey

The homepage has an eight-module course with the experiments embedded. The six [companion lessons](https://llm.eoooio.chatgpt.site/guide.html#1) below group related experiments and point to the same assessments.

### 1. Turn text into a task

Where does the answer come from when there are no labels? Type *the moon rises* into the [tokenizer](https://llm.eoooio.chatgpt.site/#tokenize), then move one position at a time through the [training pairs](https://llm.eoooio.chatgpt.site/#pairs). At *moon*, the next token in the text supplies the target, *rises*. Try splitting the sentence across two lines and see which pair disappears.

### 2. Teach one prediction

Choose *moon → rises* in [One training step](https://llm.eoooio.chatgpt.site/#training-step). Predict which scores will move, then replay the update from identical weights at different learning rates. Watch what happens to the probability of *rises* and the loss on that pair. After training the bigram model, [sample a continuation](https://llm.eoooio.chatgpt.site/#generate) and change the temperature to see how often a less likely token gets a turn.

**[Knowledge check 1 · Tokens and loss](https://llm.eoooio.chatgpt.site/checks.html#1)** — Make a prediction, mark how sure you are, then try a changed condition. All three checks are optional and let you revisit the experiment, read the explanation, and retry.

### 3. Run a controlled experiment

[Train the bigram model](https://llm.eoooio.chatgpt.site/#train) and compare training and held-out loss with different amounts of regularization. Then [change the training data](https://llm.eoooio.chatgpt.site/#training-data). Two copies start from identical weights. Add a counterexample to one corpus and repeat it to measure how a single observation can shift a forecast. In [Find the best checkpoint](https://llm.eoooio.chatgpt.site/#checkpoints), train past the lowest validation loss, scrub back through the epochs, and inspect which individual predictions improved or got worse.

### 4. Discover why context matters

Compare *the dog near the gate* with *the cat near the gate*. A bigram model sees the same final token in both. In the [attention experiment](https://llm.eoooio.chatgpt.site/#attention), click *gate* and trace how its query compares with earlier keys, how the scores become attention weights, and how those weights mix the values. In the [transformer explorer](https://llm.eoooio.chatgpt.site/#layers), switch between the two sentences at each stage. Find the first point where the vectors for *gate* diverge, then follow the attention and feed-forward updates through both blocks to the next-token forecast.

**[Knowledge check 2 · Generalization and context](https://llm.eoooio.chatgpt.site/checks.html#2)** — Use validation evidence to judge a checkpoint and reason about what an earlier token can change.

### 5. Follow the training signal backward

In [One decoder training step](https://llm.eoooio.chatgpt.site/#decoder-step), give the dog prefix the surprising target *purrs*. Follow its loss gradient back through the decoder, apply one update, and check the new forecast. In the [mini-batch experiment](https://llm.eoooio.chatgpt.site/#mini-batch), find two examples that pull one weight in opposite directions. Keep those examples and [reverse their order](https://llm.eoooio.chatgpt.site/#training-order). Compare one averaged update with A then B and B then A. In the sequential runs, the first example changes the weights that the second example learns from.

**[Knowledge check 3 · Gradients and training order](https://llm.eoooio.chatgpt.site/checks.html#3)** — Predict what happens when two gradients compete and when the second gradient is calculated at updated weights.

### 6. Train a decoder from scratch

In the [capstone](https://llm.eoooio.chatgpt.site/capstone.html), choose two learning rates. Both two-block decoders start from the same random weights and see the same shuffled training targets on the same budget. Inspect the validation curves and sample forecasts, select a recipe and epoch, and record your reason. Only then reveal the held-out test result. Generate text from the weights you kept and export the run as JSON if you want to replay it.

### Practical final · Defend a checkpoint

[Take the final challenge](https://llm.eoooio.chatgpt.site/capstone.html?final=1) for a fresh run. Record your initial hypothesis before training. That prediction is ungraded, so you can change your mind when the evidence comes in. The exam awards one point for each decision:

1. Select a checkpoint with the lowest recorded validation loss across both recipes.
2. Correctly compare the two recipes’ validation losses at the epoch you selected.
3. Explain what performance on the reserved test sentences tells you about generalization.

Your result includes feedback on each decision. You can return to any lesson or take the final again with a fresh seed.

## Run it locally

From the repository root, serve the static site with Python 3, then open [the local learning path](http://localhost:8000/). The experiments use vanilla JavaScript and bundled weights and require no build step or API key.

```sh
python3 -m http.server 8000 --directory dist
```

To check an exported capstone run in a Python environment with PyTorch installed, run:

```sh
python3 dist/replay_run.py llm-lab-run.json
```

The replay checks the initial prediction, the first four-target training step, the selected weights’ prediction, and the held-out loss.

## Inside the lab

| Area | Source |
| --- | --- |
| Bigram training and loss | [model.js](dist/model.js) |
| Single-head attention and its arithmetic | [attention.js](dist/attention.js) and [trace.js](dist/trace.js) |
| Two-block decoder, hidden states, and gradients | [decoder.js](dist/decoder.js), [layers.js](dist/layers.js), and [decoder-backward.js](dist/decoder-backward.js) |
| From-scratch training | [course-model.js](dist/course-model.js) and [course-worker.js](dist/course-worker.js) |
| Guided lessons, check questions, and final grading | [guide.js](dist/guide.js), [check-content.js](dist/check-content.js), and [final-challenge.js](dist/final-challenge.js) |

The attention inspector and the transformer explorer use separate pretrained models fitted to 48 synthetic animal sentences. To rebuild their bundled weights with NumPy, run the following from the repository root. The scripts overwrite [head.js](dist/head.js) and [decoder-weights.js](dist/decoder-weights.js), respectively.

```sh
python3 scripts/train_attention.py
python3 scripts/train_decoder.py
```
