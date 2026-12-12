"""Dark-memory recovery (after Plato's Key section 3), for every donor.

Candidates: held-out (val+test) facts the donor LLM recalls and the recipient does not.
Dark memory: the recipient ranks the correct answer first among up to 50 same-relation answers
(mean token log-prob of the answer after the prompt).
Recovery: replace the recipient's key of the same fact with the mapped donor vector for that subject
(train-fitted map, layers/dims chosen on validation in the main run); success if the recipient now generates
the correct answer.
"""
import argparse
import json
import os
import random

import numpy as np
import torch

from experiment import Exp, Static, bootstrap, llm_dir, load_static
from facts import ROOT, split_of
from lm import norm


@torch.no_grad()
def rank_first(lm, fact, candidates):
    """True if the fact's object has the highest mean answer-token log-prob among candidates."""
    ids, _ = lm.encode(fact)
    seqs = [ids + lm.tok(" " + c, add_special_tokens=False)["input_ids"] for c in candidates]
    L = max(map(len, seqs))
    pad = lm.tok.pad_token_id
    x = torch.full((len(seqs), L), pad, dtype=torch.long)
    m = torch.zeros((len(seqs), L), dtype=torch.long)
    for b, s in enumerate(seqs):
        x[b, :len(s)] = torch.tensor(s)
        m[b, :len(s)] = 1
    logp = torch.log_softmax(lm.model(input_ids=x.cuda(), attention_mask=m.cuda()).logits.float(), -1)
    scores = []
    for b, s in enumerate(seqs):
        tgt = torch.tensor(s[len(ids):], device="cuda")
        pos = torch.arange(len(ids) - 1, len(s) - 1, device="cuda")
        scores.append(logp[b, pos, tgt].mean().item())
    return int(np.argmax(scores)) == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipient", default="qwen")
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    run = os.path.join(ROOT, "runs", f"exp_{a.recipient}_{a.tag}")
    R = json.load(open(os.path.join(run, "results.json")))
    I = R["info"]
    statics = I["statics"]
    E = Exp(I["recipient"], I["llm_donor"], statics, I["mode"], I["seed"])
    rec = {m: json.load(open(os.path.join(llm_dir(E.mode), m, "recall.json")))["recall"] for m in (E.rname, E.dname)}
    cover = {i for i in range(len(E.facts))}
    if statics:
        subs = set.intersection(*[set(load_static(n)[0]) for n in statics])
        cover = {i for i, f in enumerate(E.facts) if f["subject"] in subs}
    cand = [i for i, f in enumerate(E.facts) if not f["demo"] and i in cover
            and split_of(f["subject"], E.seed) in ("val", "test") and rec[E.dname][i] and not rec[E.rname][i]]
    objs = {}
    for f in E.facts:
        objs.setdefault(f["relation"], set()).add(f["object"])
    dark = []
    for i in cand:
        f = E.facts[i]
        others = sorted(o for o in objs[f["relation"]] if norm(o) != norm(f["object"]))
        others = random.Random(i).sample(others, min(49, len(others)))
        if rank_first(E.lm, f, [f["object"]] + others):
            dark.append(i)
    print(f"candidates {len(cand)}, dark memories {len(dark)}", flush=True)
    E.pairs["dark"] = [(i, i) for i in dark]
    out = {"candidates": len(cand), "dark": len(dark), "donors": {}}

    def run_donor(name, layer, fn):
        acc, _, hits = E.transfer("dark", layer, fn)
        out["donors"][name] = {"recovered": int(sum(hits)), "rate": acc, "ci95": bootstrap(hits)}
        print(f"{name}: recovered {sum(hits)}/{len(hits)} = {acc:.3f}", flush=True)

    T = R["test"]
    _, la, lb = T["llm_donor"]["cfg"].split("|")
    run_donor("llm_donor", int(lb), E.llm(int(la), int(lb)))
    if "llm_donor_bare_subject" in T:
        _, la, lb = T["llm_donor_bare_subject"]["cfg"].split("|")
        run_donor("llm_donor_bare_subject", int(lb), E.llm_bare(int(la), int(lb)))
    lb = int(T["random_codes"]["cfg"].split("|")[1])
    run_donor("random_codes", lb, E.random(lb))
    for name in statics:
        head, lb = T[name]["cfg"].split("|")
        k = int(head.split("@")[1])
        run_donor(name, int(lb), E.static(Static(name, k), int(lb)))
        run_donor(name + "_shuffled_entities", int(lb), E.static(Static(name, k, shuffle=True), int(lb)))
    json.dump(out, open(os.path.join(run, "dark.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
