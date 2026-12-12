"""Markdown summary of runs/exp_<recipient>_<tag>/results.json (+ dark.json).

Swap pairs sample donor facts with replacement within a relation, so donor subjects repeat and a few
low-cardinality relations dominate the pair count. Reported per donor:
  micro   : mean over test pairs, with a pair-level bootstrap CI (treats pairs as independent)
  clus CI : bootstrap over donor subjects (all pairs sharing a donor subject resampled together)
  macro   : mean of per-relation accuracies over relations with >= MIN_REL test pairs
  hi-card : pairs in relations with >= HI_CARD distinct donor answers among test pairs
  non-maj : pairs whose donor answer is not its relation's most frequent donor answer
Paired differences vs reference donors use the same donor-subject resamples.
<donor>_kmeans64 is a 64-code compression ablation of the donor space (unsupervised clusters), not an identity test.
Answer specificity: <donor>_same_relation_substitute swaps in a different held-out subject h of the same relation
(answer different from both f's and g's) and scores g's answer. The gap (own minus substitute) shows the vector carries
the relation-relevant attribute of its subject (e.g. which continent), not just the relation's type. Because h differs
in answer and identity together, the gap does not establish unique entity identification: a vector encoding only the
answer attribute would pass.
"""
import collections
import json
import os
import sys
from math import comb

import numpy as np

from facts import ROOT, load

MIN_REL, HI_CARD, B = 5, 10, 2000


def mcnemar(a, b):
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n = n01 + n10
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n)


def main(run_name):
    run = os.path.join(ROOT, "runs", run_name)
    R = json.load(open(os.path.join(run, "results.json")))
    T = R["test"]
    facts = load()
    P = R["pairs"]["test"]
    assert len(P) == len(T["self_swap"]["hits"])
    rel = np.array([facts[i]["relation"] for i, _ in P])
    ans = np.array([facts[j]["object"] for _, j in P])
    dsub = [facts[j]["subject"] for _, j in P]
    S = {k: v for k, v in T.items() if v.get("subst")}
    T = {k: v for k, v in T.items() if not v.get("subst")}
    H = {k: np.asarray(v["hits"], float) for k, v in T.items()}

    rels = [r for r, n in collections.Counter(rel.tolist()).items() if n >= MIN_REL]
    card = {r: len(set(ans[rel == r].tolist())) for r in set(rel.tolist())}
    maj = {r: collections.Counter(ans[rel == r].tolist()).most_common(1)[0][0] for r in set(rel.tolist())}
    hi = np.array([card[r] >= HI_CARD for r in rel])
    nonmaj = np.array([a != maj[r] for r, a in zip(rel, ans)])

    cid = {s: i for i, s in enumerate(sorted(set(dsub)))}
    c = np.array([cid[s] for s in dsub])
    C = len(cid)
    rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(B)])  # B x C cluster weights
    n_c = np.bincount(c, minlength=C)

    def boot(h):
        return (W @ np.bincount(c, weights=h, minlength=C)) / (W @ n_c)

    def ci(x):
        return f"{np.percentile(x, 2.5):.3f}-{np.percentile(x, 97.5):.3f}"

    print(f"### {run_name}\n\n`{json.dumps(R['info'])}`\n")
    print(f"Test pairs {len(P)}; distinct donor subjects {C}; relations with >= {MIN_REL} pairs: {len(rels)}; "
          f"hi-card pairs {int(hi.sum())}; non-majority-answer pairs {int(nonmaj.sum())}.\n")
    print("| donor | micro | pair CI | donor-clustered CI | macro | hi-card | non-maj | config |")
    print("|---|---|---|---|---|---|---|---|")
    order = sorted(T, key=lambda k: -H[k].mean())
    for k in order:
        h, v = H[k], T[k]
        macro = np.mean([h[rel == r].mean() for r in rels])
        print(f"| {k} | {h.mean():.3f} | {v['ci95'][0]:.3f}-{v['ci95'][1]:.3f} | {ci(boot(h))} | {macro:.3f} | "
              f"{h[hi].mean():.3f} | {h[nonmaj].mean():.3f} | `{v['cfg']}` |")

    refs = [k for k in ("llm_donor", "relation_centroid", "random_codes") if k in T]
    print("\nPaired differences (donor - reference), donor-clustered 95% CI; pair-level exact McNemar p:\n")
    print("| donor | " + " | ".join(f"vs {r}" for r in refs) + " |")
    print("|---|" + "---|" * len(refs))
    for k in order:
        cells = []
        for r in refs:
            d = boot(H[k]) - boot(H[r])
            cells.append(f"{H[k].mean() - H[r].mean():+.3f} [{ci(d)}] p={mcnemar(H[k], H[r]):.1g}")
        print(f"| {k} | " + " | ".join(cells) + " |")

    big = sorted([r for r in rels if (rel == r).sum() >= 20], key=lambda r: -(rel == r).sum())
    other = ~np.isin(rel, big)
    show = [k for k in order if not any(t in k for t in ("pca", "_k1", "_k2", "_k5", "_k6"))]
    print("\nPer relation (test transfer accuracy):\n")
    print("| relation | n | answers | top-answer share | " + " | ".join(show) + " |")
    print("|---|---|---|---|" + "---|" * len(show))
    for r in big + ["(other)"]:
        m = other if r == "(other)" else rel == r
        top = "" if r == "(other)" else f"{collections.Counter(ans[m].tolist()).most_common(1)[0][1] / m.sum():.2f}"
        nans = len(set(ans[m].tolist()))
        print(f"| {r} | {int(m.sum())} | {nans} | {top} | " + " | ".join(f"{H[k][m].mean():.2f}" for k in show) + " |")

    if S:
        hs = R["substitutes"]["test"]
        keep = np.array([h is not None for h in hs])
        print("\nAnswer-specificity control (same-relation substitute with a different answer; donor-clustered 95% CI of the gap; not a unique-identity test):\n")
        print("| donor | own vector -> g answer | substitute vector -> g answer | gap | substitute vector -> h answer |")
        print("|---|---|---|---|---|")
        Wk, ck = W, c
        for k, v in sorted(S.items()):
            base = k.replace("_same_relation_substitute", "")
            own = H[base][keep]
            sub = np.asarray(v["hits"], float)
            n_k = np.bincount(ck[keep], minlength=C)
            gap = (Wk @ np.bincount(ck[keep], weights=own - sub, minlength=C)) / (Wk @ n_k)
            print(f"| {base} | {own.mean():.3f} | {sub.mean():.3f} | {own.mean() - sub.mean():+.3f} [{ci(gap)}] | "
                  f"{v['substitute_answer_acc']:.3f} |")

    dp = os.path.join(run, "dark.json")
    if os.path.exists(dp):
        D = json.load(open(dp))
        print(f"\nDark memories: {D['dark']} of {D['candidates']} donor-only recalls (pair-level CI)\n")
        print("| donor | recovered | rate | 95% CI |\n|---|---|---|---|")
        for k, v in sorted(D["donors"].items(), key=lambda kv: -kv[1]["rate"]):
            print(f"| {k} | {v['recovered']} | {v['rate']:.3f} | {v['ci95'][0]:.3f}-{v['ci95'][1]:.3f} |")


if __name__ == "__main__":
    main(sys.argv[1])
