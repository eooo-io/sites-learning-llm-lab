"""Rebuild the lab's single attention head using NumPy and synthetic sentences."""
import json
from pathlib import Path
import numpy as np

rng = np.random.default_rng(49)
subjects = {"dog": "barks", "puppy": "barks", "cat": "purrs", "kitten": "purrs",
            "bird": "sings", "robin": "sings", "cow": "moos", "calf": "moos"}
frames = ["the {} near the gate", "a {} by the window", "the {} in the garden",
          "the {} behind the fence", "a {} at the door", "the {}"]
lines = [(frame.format(subject) + " " + verb + " .").split()
         for subject, verb in subjects.items() for frame in frames]
vocab = ["<unk>"] + sorted(set(word for line in lines for word in line))
ids = {w: i for i, w in enumerate(vocab)}
examples = [(line[:i], line[i]) for line in lines for i in range(1, len(line))]
length = max(len(prefix) for prefix, _ in examples)
tokens = np.zeros((len(examples), length), dtype=int)
mask = np.zeros_like(tokens, dtype=bool)
last = []
for i, (prefix, _) in enumerate(examples):
    tokens[i, :len(prefix)] = [ids[word] for word in prefix]
    mask[i, :len(prefix)] = True
    last.append(len(prefix) - 1)
rows = np.arange(len(examples))
query_ids = tokens[rows, last]
targets = [ids[target] for _, target in examples]
d = 12
q, k, v = [rng.normal(0, .16, (len(vocab), d)) for _ in range(3)]
out = rng.normal(0, .16, (d, len(vocab)))
params = [q, k, v, out]
moment, variance = [[np.zeros_like(x) for x in params] for _ in range(2)]

def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

for step in range(1, 451):
    queries, keys, values = q[query_ids], k[tokens], v[tokens]
    scores = np.einsum("nd,nld->nl", queries, keys) / np.sqrt(d)
    scores += .10 * (np.arange(length) - np.array(last)[:, None])
    weights = softmax(np.where(mask, scores, -1e9))
    context = np.einsum("nl,nld->nd", weights, values)
    probs = softmax(context @ out)
    probs[rows, targets] -= 1
    probs /= len(examples)
    dc = probs @ out.T
    dw = np.einsum("nd,nld->nl", dc, values)
    ds = weights * (dw - (dw * weights).sum(axis=1, keepdims=True)) / np.sqrt(d)
    dq, dk, dv = [np.zeros_like(x) for x in (q, k, v)]
    np.add.at(dq, query_ids, np.einsum("nl,nld->nd", ds, keys))
    np.add.at(dk, tokens, ds[:, :, None] * queries[:, None, :])
    np.add.at(dv, tokens, weights[:, :, None] * dc[:, None, :])
    for p, g, m, s in zip(params, (dq, dk, dv, context.T @ probs), moment, variance):
        m *= .9
        m += .1 * g
        s *= .999
        s += .001 * g**2
        p -= .025 * (m / (1 - .9**step)) / (np.sqrt(s / (1 - .999**step)) + 1e-8)
# Unseen words contribute a neutral vector. Suppress the unknown output at inference.
for matrix in (q, k, v):
    matrix[0] = 0
data = dict(vocab=vocab, **{name: p.round(7).tolist() for name, p in zip(("q","k","v","out"), params)})
Path(__file__).resolve().parents[1].joinpath("dist/head.js").write_text("const head = " + json.dumps(data, separators=(",", ":")) + ";\n")
