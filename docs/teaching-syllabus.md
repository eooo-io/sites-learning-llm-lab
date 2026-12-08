# How a Language Model Learns and Predicts

An instructor-led course for curious adults and technical colleagues. Allow four 75-minute classes. Learners need a browser and somewhere to record predictions. No coding or algebra is required.

By the end, each learner should be able to trace a prompt to its next-token forecast, explain what changes during training and generation, and defend a checkpoint choice with evidence from their own run.

## Before class

Open the eight-module course on the hosted Lab. The module numbers below refer to that course. The six-lesson guide in the repository groups the experiments differently. Open the Observatory’s 2D and 3D views in a second tab. Check both sites from a learner account before assigning individual work. If Observatory access is limited to the instructor, project it and have pairs direct the experiments. [LLM Lab course outline](https://llm.eoooio.chatgpt.site/#course) · [Transformer Observatory](https://transformer.eoooio.chatgpt.site/)

Use one notebook prompt throughout: **“I predict ___. I changed ___. I observed ___.”** Give everyone a minute to commit to a prediction. Change one thing, read one result, then introduce the term that explains it. Ask learners to keep surprising results for discussion.

## Class 1 · Where does the answer come from?

**Modules 1–2.** Learners identify repeated tokens and turn a sentence into input–target pairs.

- **0–10 min.** Show “the dog near the gate” in the Observatory. Ask whether replacing *dog* with *cat* should change the next-word forecast when the final word is still *gate*. Record the vote and save the comparison for Class 4.
- **10–30 min.** Find two copies of *the*. Predict whether they have the same number, change one word, and read its ID. Introduce *token*, *vocabulary*, and *token ID*. This lab’s tokenizer works with whole words in the example. [Module 1 · Turn text into tokens](https://llm.eoooio.chatgpt.site/#learn/tokenize)
- **30–55 min.** Write *the moon rises* on paper. Cover *rises* and ask what the model can see and what the sentence supplies as the answer. Move forward one position in the Lab. Name the visible input and the observed *target*. [Module 2 · Build training pairs](https://llm.eoooio.chatgpt.site/#learn/pairs)
- **55–75 min.** Pairs exchange three-word sentences and produce the two adjacent training pairs. Exit question: How can *moon* be the target in one pair and the input in the next? Listen for an explanation that depends on its position.

## Class 2 · What changes when a model learns?

**Modules 3–5.** Learners distinguish changing learned weights from extending a sequence.

- **0–20 min.** Predict what happens to the chance of *rises* after one update on *moon → rises*. Record its probability before and after. Ask whether the model could improve even if its top-ranked word stayed the same. Introduce *weight* and *loss*. [Module 3 · Follow one weight update](https://llm.eoooio.chatgpt.site/#learn/training-step)
- **20–35 min.** Train one epoch and read the practice loss again. Have a learner explain what examples the model saw during that epoch. [Module 4 · Train on the whole corpus](https://llm.eoooio.chatgpt.site/#learn/train)
- **35–55 min.** Sample twice. After the first draw, predict which word will supply the input for the second. Introduce *forward pass*, *sampling*, and *inference*. [Module 5 · Generate one token at a time](https://llm.eoooio.chatgpt.site/#learn/generate)
- **55–75 min.** Switch to the Observatory, generate one token, and identify the extended input for the next pass. Exit question: When you pressed **Update once** and **Generate one token**, what changed each time? Look for “the weights” in the first case and “the input sequence” in the second. [2D Signal Map](https://transformer.eoooio.chatgpt.site/#signal-map)

## Class 3 · How do we know it learned something useful?

**Modules 6–7.** Learners use a controlled comparison and choose a checkpoint using validation evidence.

- **0–30 min.** Predict which model will give *glows* a higher probability after *moon*. Add four copies of *the moon glows* to one training set, keep the other settings fixed, and compare the two probabilities. Ask what that result tells us about a sentence neither model practiced. [Module 6 · Change the training data](https://llm.eoooio.chatgpt.site/#learn/training-data)
- **30–55 min.** Train for 40 epochs. Compare validation loss at the final epoch and an earlier one. Each pair chooses a checkpoint and writes down the two values behind its decision. Introduce *validation set*, *checkpoint*, and *overfitting*. [Module 7 · Choose a checkpoint](https://llm.eoooio.chatgpt.site/#learn/checkpoints)
- **55–75 min.** Assign one partner to argue for the last checkpoint because its practice loss is low. The other presents the validation evidence. Exit question: Why keep a separate test set after choosing a checkpoint?

## Class 4 · How does an earlier word reach the prediction?

**Module 8 and capstone.** Learners trace a contextual prediction and defend a trained model.

- **0–15 min.** Revisit the opening vote. Compare *the dog near the gate* with *the cat near the gate*. Inspect *gate* at the input, then after the first attention update. Record the first point where its numbers differ. Name those numbers the token’s *hidden state*. [Module 8 · Use earlier words as context](https://llm.eoooio.chatgpt.site/#learn/attention)
- **15–35 min.** Locate *gate* on the 2D map. Change only the animal and read the change in the forecast for *barks*. Switch to 3D, select the first block’s causal attention component, then follow the path to the vocabulary readout. Ask why a bigram model would use the same forecast for both prefixes. [2D Signal Map](https://transformer.eoooio.chatgpt.site/#signal-map) · [3D Assembly](https://transformer.eoooio.chatgpt.site/#3d-assembly)
- **35–50 min.** Pairs rehearse a one-minute explanation. One partner operates the model while the other points out where information from the animal first reaches *gate*. Swap roles and explain how the final state becomes a forecast.
- **50–75 min.** Train the two capstone recipes. Choose a checkpoint using validation evidence and record the reason **before revealing the held-out test result**. Generate a continuation. Partners present their decisions to one another, allowing two minutes each. [LLM Lab capstone](https://llm.eoooio.chatgpt.site/capstone.html)

## Evidence of completion

Collect two things from each learner:

1. **A prediction trace.** Show what stayed the same at *gate*, where the hidden state first changed, and how the next-token forecast differed when the animal changed.
2. **A checkpoint decision.** Identify the recipe and epoch, cite the validation evidence used to choose them, report the reserved test result, and name one limitation of evaluating on this small synthetic dataset.

## Optional depth

Use the Lab’s visual fundamentals when learners ask how a layer handles many numbers at once. For “How does it know which weight to change?”, replay one decoder training step. Pause after calculating gradients and again after applying the update. A forward pass produces scores, backpropagation computes gradients, and the optimizer uses those gradients to update the weights. Mini-batches, stochastic gradients, and training order make good extensions for a technical group. [Decoder training step](https://llm.eoooio.chatgpt.site/#learn/attention/decoder-step) · [Mini-batch experiment](https://llm.eoooio.chatgpt.site/#learn/attention/mini-batch)
