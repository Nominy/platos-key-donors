"""Linear-probe baseline: how well is each test subject's answer linearly decodable from each representation?

Per relation, a closed-form ridge classifier (one-hot answers of the train facts) on centered features; the ridge
strength is chosen on validation facts (pooled over relations). Reported on test facts: accuracy over all facts
and over facts whose answer occurs among that relation's train answers (a probe cannot output unseen answers).
Representations use the configurations selected for transfer in runs/<run>/results.json. CPU only.
"""
import json
import os
import sys

import numpy as np

from experiment import Static, eval_sets, llm_dir
from facts import ROOT
from lm import norm

ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


def features(R, facts):
    I, T = R["info"], R["test"]
    rk = np.load(os.path.join(llm_dir(I["mode"]), I["recipient"], "keys.npy"), mmap_mode="r")
    dk = np.load(os.path.join(llm_dir(I["mode"]), I["llm_donor"], "keys.npy"), mmap_mode="r")
    _, la, lb = T["llm_donor"]["cfg"].split("|")
    out = {"llm_donor": lambda ids: np.asarray(dk[ids, int(la)], np.float64),
           "recipient_own_key": lambda ids: np.asarray(rk[ids, int(lb)], np.float64)}
    for name in I["statics"]:
        kk = int(T[name]["cfg"].split("|")[0].split("@")[1])
        st = Static(name, kk)
        out[name] = lambda ids, st=st: st([facts[i] for i in ids])
    return out


def probe(X, facts, split):
    rel = {s: np.array([facts[i]["relation"] for i in split[s]]) for s in split}
    ans = {s: np.array([norm(facts[i]["object"]) for i in split[s]]) for s in split}
    Xs = {s: X(split[s]) for s in split}
    preds = {}
    for al in ALPHAS:
        out = {"val": np.empty(len(split["val"]), object), "test": np.empty(len(split["test"]), object)}
        for r in np.unique(rel["train"]):
            m = rel["train"] == r
            A = Xs["train"][m]
            mu = A.mean(0)
            Ac = A - mu
            cls, y = np.unique(ans["train"][m], return_inverse=True)
            Y = np.eye(len(cls))[y]
            Y -= Y.mean(0)
            if len(cls) == 1:  # a single training answer (or a single training fact): the probe predicts it
                W = np.zeros((Ac.shape[1], 1))
            elif len(Ac) > Ac.shape[1]:
                G = Ac.T @ Ac
                W = np.linalg.solve(G + al * np.trace(G) / len(G) * np.eye(len(G)), Ac.T @ Y)
            else:  # dual form when features outnumber examples
                K = Ac @ Ac.T
                W = Ac.T @ np.linalg.solve(K + al * np.trace(K) / len(K) * np.eye(len(K)), Y)
            for s in ("val", "test"):
                q = rel[s] == r
                if q.any():
                    out[s][q] = cls[np.argmax((Xs[s][q] - mu) @ W, 1)]
        preds[al] = out
    acc = {al: np.mean(preds[al]["val"] == ans["val"]) for al in ALPHAS}
    best = max(acc, key=acc.get)
    hit = preds[best]["test"] == ans["test"]
    seen = np.array([a in set(ans["train"][rel["train"] == r]) for a, r in zip(ans["test"], rel["test"])])
    return {"alpha": best, "acc": float(hit.mean()), "acc_seen": float(hit[seen].mean()), "n": int(len(hit)),
            "n_seen": int(seen.sum()), "test_ids": [int(i) for i in split["test"]], "hits": hit.astype(int).tolist()}


def main(run_name):
    run = os.path.join(ROOT, "runs", run_name)
    R = json.load(open(os.path.join(run, "results.json")))
    I = R["info"]
    facts, _, split, _, _ = eval_sets(I["statics"], (I["recipient"], I["llm_donor"]), I["mode"], I["seed"])
    res = {name: probe(X, facts, split) for name, X in features(R, facts).items()}
    json.dump(res, open(os.path.join(run, "probe.json"), "w"))
    print(f"{run_name}: test facts {res['llm_donor']['n']}, seen-answer {res['llm_donor']['n_seen']}")
    for k, v in res.items():
        print(f"  {k:20s} probe acc {v['acc']:.3f}  seen-answer acc {v['acc_seen']:.3f}  alpha {v['alpha']}")


if __name__ == "__main__":
    for r in sys.argv[1:]:
        main(r)
