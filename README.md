# LLM Lab

[![LLM Lab. Inside the language model. A hand-drawn-style signal runs from input through transformation to output.](docs/assets/llm-lab-banner.svg)](https://llm.eoooio.chatgpt.site)

**What happens to a prediction when you change one word, one weight, or one training setting?** LLM Lab is an interactive field guide where you can test those questions in your browser. Train a tiny language model from scratch, then look inside two pretrained models to see where context enters a prediction.

[Open the lab](https://llm.eoooio.chatgpt.site) · [Explore the transformer](https://llm.eoooio.chatgpt.site/#layers) · [Search the glossary](https://llm.eoooio.chatgpt.site/glossary.html)

## Follow the learning path

[Start the six guided lessons](https://llm.eoooio.chatgpt.site/guide.html) to move from training pairs through gradients, validation, context, and controlled experiments. Reflections and completed lessons are saved in the current browser.

In the [from-scratch capstone](https://llm.eoooio.chatgpt.site/capstone.html), train two two-block decoders on the same shuffled targets with different learning rates. Inspect checkpoints, commit to a choice using validation data, then reveal the test result and sample from the kept weights. Export the run before closing the tab.

To verify an exported run locally in a Python environment with PyTorch installed:

```sh
python dist/replay_run.py llm-lab-run.json
```

The script checks the initial prediction, a four-target SGD step, the selected weights’ prediction, and test loss.

## Check your understanding

[Three optional knowledge checks](https://llm.eoooio.chatgpt.site/checks.html) cover tokens and loss, validation and context, and gradient updates. Commit to a prediction, record confidence, open the relevant experiment, and try a changed condition. Progress and retry scores stay in the browser.

The [practical final](https://llm.eoooio.chatgpt.site/capstone.html?final=1) trains two recipes from a fresh shared initialization. It awards points for checkpoint selection, reading validation evidence, and interpreting held-out results. Your initial hypothesis and written rationale are saved for reflection.

## A two-minute experiment

1. Open the [transformer explorer](https://llm.eoooio.chatgpt.site/#layers) and follow **gate** in *the dog near the gate*.
2. At **Input embedding**, switch **Sentence version** from *Original* to *Edited*. The earlier word changes from *dog* to *cat*. The eight numbers for *gate* stay the same.
3. Select **Self-attention** in the first block and switch versions again. Compare the update that each sentence adds to *gate*. Then choose **Next-token forecast** to see the leading prediction move from *barks* to *purrs*.

## What you can change

| Experiment | Try it |
| --- | --- |
| [Tokenize](https://llm.eoooio.chatgpt.site/#tokenize) and [build pairs](https://llm.eoooio.chatgpt.site/#pairs) | Edit the practice sentences. Follow one repeated token ID into the examples used for next-token training. |
| [One training step](https://llm.eoooio.chatgpt.site/#training-step) | Predict score directions for one pair, then replay a gradient update from identical weights at different learning rates. Compare target probability and pair loss. |
| [One decoder training step](https://llm.eoooio.chatgpt.site/#decoder-step) | Follow a next-token loss backward through both decoder blocks and the embeddings, then compare the probabilities after one update. |
| [Two-example mini-batch](https://llm.eoooio.chatgpt.site/#mini-batch) | Pick two training examples, inspect opposing gradients on a shared weight, and compare individual and averaged SGD updates on either prefix. |
| [Training order](https://llm.eoooio.chatgpt.site/#training-order) | Keep the two examples fixed and compare one mini-batch with two sequential steps in either order. Follow the target probability after each update. |
| [Train](https://llm.eoooio.chatgpt.site/#train) | Train for 25 epochs, reset, then repeat with L2 regularization at 0.20. Compare the practice and held-out loss curves. |
| [Change the training data](https://llm.eoooio.chatgpt.site/#training-data) | Add a counterexample to one corpus, repeat it, and compare next-token probabilities and evaluation loss from identical starting weights. |
| [Find the best checkpoint](https://llm.eoooio.chatgpt.site/#checkpoints) | Train past the lowest validation loss, keep an epoch, and compare individual held-out predictions across checkpoints. |
| [Generate](https://llm.eoooio.chatgpt.site/#generate) | Sample from your trained bigram model. Change the temperature and watch the probability distribution shift. |
| [Inspect attention](https://llm.eoooio.chatgpt.site/#attention) | Click a word, replace an earlier word, and trace the query, keys, values, and attention weights behind the forecast. |
| [Follow the hidden layers](https://llm.eoooio.chatgpt.site/#layers) | Track one position through two decoder blocks. Inspect both attention heads, the feed-forward updates, and the final logits. |

The checkpoint experiment uses its own fixed run. The data comparison trains two independent copies. The other bigram modules share a trainable **bigram model**. The attention inspector and transformer explorer use **separate pretrained models**, both fitted to 48 synthetic animal sentences. Their deliberately small vocabulary makes it practical to inspect every vector. The [glossary](https://llm.eoooio.chatgpt.site/glossary.html) connects 82 terms to the experiments.

## Run locally

From the repository root, start a static server with Python 3.

```sh
python3 -m http.server 8000 --directory dist
```

Open [localhost:8000](http://localhost:8000). The browser runs the experiments using vanilla JavaScript and the bundled weights. It needs no API key, build step, or model download.

## Explore the source

| Start here | What it contains |
| --- | --- |
| [model.js](dist/model.js) | Tokenization, bigram gradients, regularization, and loss measurement. |
| [attention.js](dist/attention.js) and [trace.js](dist/trace.js) | The single-head forward pass and the arithmetic shown by the inspector. |
| [decoder.js](dist/decoder.js) and [layers.js](dist/layers.js) | The two-block decoder and its per-position hidden-state visualizations. |
| [Training scripts](scripts/) | The synthetic corpus and NumPy implementations that produce both sets of bundled weights. |

To retrain the two pretrained models, use a Python environment with NumPy installed and run the commands below from the repository root. They overwrite [head.js](dist/head.js) and [decoder-weights.js](dist/decoder-weights.js), respectively.

```sh
python3 scripts/train_attention.py
python3 scripts/train_decoder.py
```
