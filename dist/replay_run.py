"""Verify an exported LLM Lab capstone run in PyTorch. Usage: python replay_run.py llm-lab-run.json"""
import argparse
import json
import math
from pathlib import Path

import torch

def forecast(prefix, vocab, weights):
    ids = torch.tensor([vocab.index(t) for t in prefix], device=weights["embed"].device)
    hidden = weights["embed"][ids]
    positions = torch.arange(len(prefix), device=ids.device)[:, None]
    frequency = 10000 ** (torch.arange(0, 8, 2, device=ids.device, dtype=hidden.dtype) / 8)
    angles = positions / frequency
    hidden = hidden + .25 * torch.stack([angles.sin(), angles.cos()], dim=-1).reshape(-1, 8)
    mask = torch.ones(len(ids), len(ids), device=ids.device, dtype=torch.bool).triu(1)
    def norm(x):
        return x * (x.square().mean(dim=-1, keepdim=True) + 1e-5).rsqrt()
    for b in ["0", "1"]:
        z = norm(hidden)
        q, k, v = [(z @ weights[b+key]).reshape(-1, 2, 4).transpose(0, 1) for key in "qkv"]
        scores = (q @ k.transpose(-1,-2)) / math.sqrt(4)
        mixed = (scores.masked_fill(mask, -torch.inf).softmax(-1) @ v).transpose(0,1).reshape(-1,8)
        hidden = hidden + mixed @ weights[b+"o"]
        hidden = hidden + (norm(hidden) @ weights[b+"up"]).relu() @ weights[b+"down"]
    return norm(hidden[-1]) @ weights["readout"]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run = json.loads(args.run.read_text())
    torch.set_num_threads(1)
    def load(name):
        return {k: torch.tensor(v, dtype=torch.float64, device=args.device, requires_grad=True)
                for k,v in run[name].items() if k != "vocab"}
    vocab = run["initial"]["vocab"]
    q = run["parity"]
    def check(weights, expected, label):
        probs = forecast(q["prefix"], vocab, weights).softmax(-1)
        reference = probs.new_tensor(expected)
        torch.testing.assert_close(probs, reference, atol=1e-8, rtol=1e-7)
        print(label, "verified; max probability difference", float((probs-reference).abs().max().detach()))
    w = load("initial")
    check(w,q["initialProb"],"Initial forward pass")
    optimizer = torch.optim.SGD(w.values(), lr=run["config"]["rates"][run["decision"]["arm"]])
    losses = [-forecast(p,vocab,w).log_softmax(-1)[t] for p,t in q["firstBatch"]]
    torch.stack(losses).mean().backward()
    optimizer.step()
    check(w,q["oneStepProb"],"First four-target update")
    w = load("selected")
    check(w,q["selectedProb"],"Selected checkpoint")
    with torch.no_grad():
        test = [-forecast(line[:i],vocab,w).log_softmax(-1)[vocab.index(line[i])-1]
                for line in run["corpus"]["test"] for i in range(1,len(line))]
        torch.testing.assert_close(torch.stack(test).mean(),test[0].new_tensor(run["decision"]["testLoss"]),atol=1e-8,rtol=1e-7)
        print("Held-out test loss verified:", float(torch.stack(test).mean()))
if __name__ == "__main__":
    main()
