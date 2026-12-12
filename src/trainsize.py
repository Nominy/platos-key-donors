"""Training-set-size ablation: refit each donor's map on a random subset of the training facts (whole subjects are
kept or dropped together) at the configuration selected in the full run, and evaluate on the same test swaps.
Usage: python trainsize.py <run name> [sizes...]. Resumable; writes runs/<run>/trainsize.json.
"""
import json
import os
import random
import sys


from experiment import Exp, Static
from facts import ROOT

DONORS = ("llm_donor", "text_ppmi", "wiki_links", "kb")
DRAWS = (0,)


def subsample(E, train, n, draw):
    subj = sorted({E.facts[i]["subject"] for i in train})
    random.Random(f"trainsize{draw}").shuffle(subj)
    by = {}
    for i in train:
        by.setdefault(E.facts[i]["subject"], []).append(i)
    out = []
    for s in subj:
        if len(out) >= n:
            break
        out += by[s]
    return sorted(out)


def main(run_name, sizes):
    run = os.path.join(ROOT, "runs", run_name)
    R = json.load(open(os.path.join(run, "results.json")))
    I, T = R["info"], R["test"]
    E = Exp(I["recipient"], I["llm_donor"], I["statics"], I["mode"], I["seed"])
    assert [list(p) for p in E.pairs["test"]] == [list(p) for p in R["pairs"]["test"]]
    out_p = os.path.join(run, "trainsize.json")
    out = json.load(open(out_p)) if os.path.exists(out_p) else {}
    full = list(E.split["train"])
    for n in sizes:
        for draw in DRAWS:
            for d in DONORS:
                key = f"{d}|{n}|{draw}"
                if key in out or d not in T:
                    continue
                E.split["train"] = subsample(E, full, n, draw)
                cfg = T[d]["cfg"]
                if d == "llm_donor":
                    _, la, lb = cfg.split("|")
                    lb = int(lb)
                    fn = E.llm(int(la), lb)
                else:
                    head, lb = cfg.split("|")
                    lb = int(lb)
                    fn = E.static(Static(d, int(head.split("@")[1])), lb)
                acc, _, hits = E.transfer("test", lb, fn)
                out[key] = {"acc": acc, "n_train": len(E.split["train"]), "hits": hits}
                json.dump(out, open(out_p + ".tmp", "w"))
                os.replace(out_p + ".tmp", out_p)
                print(f"{run_name} {key} n_train={len(E.split['train'])} acc={acc:.3f}", flush=True)
    E.split["train"] = full


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]] or [250, 700])
