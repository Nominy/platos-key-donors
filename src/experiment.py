"""Plato's Key protocol with gradient-free donors.

Recipient LLM R (frozen). Donor representations of the subject:
  - LLM donor keys (another frozen LLM, contextual, at layer lA; or the bare subject after "Topic: ")
  - static donor vectors (subject -> vector, from donors/<name>.npz)
  - controls: random codes, entity-shuffled static vectors, shuffled-rotation LLM map, relation centroid
Map: closed-form orthogonal Procrustes + one global scale (Hazy Research, 2026); ridge regression with rescaling
as a more flexible baseline.
Transfer: replace R's hidden state at the last subject token (layer lB) of fact f with the mapped donor vector for
fact g (same relation, different answer); success if R generates g's answer.
Layers / dimensions / ridge strength are chosen on validation transfer accuracy; test is reported once.
"""
import argparse
import json
import os
import random
import time

import numpy as np

from facts import DATA, ROOT, load, split_of, u01
from lm import LM, MODELS, matches, norm

DONOR_DIR = os.path.join(DATA, "donors")
RIDGE_ALPHAS = (1e-3, 1e-2, 1e-1, 1.0)


def llm_dir(mode):
    return os.path.join(DATA, "llm" if mode == "fewshot" else "llm_zs")


def load_static(name):
    z = np.load(os.path.join(DONOR_DIR, name + ".npz"), allow_pickle=False)
    return {s: i for i, s in enumerate(z["subjects"].tolist())}, z["X"].astype(np.float64)


class Static:
    """Subject -> vector lookup, optional truncation to k dims (columns ordered by importance).
    shuffle: consistent random reassignment of vectors to subjects (destroys identity and type).
    clusters: replace each vector by its k-means centroid (64-code compression ablation)."""

    def __init__(self, name, k=None, shuffle=False, clusters=None):
        self.name, (idx, X) = name, load_static(name)
        if k:
            X = X[:, :k]
        if shuffle:
            X = X[np.random.default_rng(0).permutation(len(X))]
        if clusters:
            from sklearn.cluster import KMeans
            km = KMeans(clusters, n_init=4, random_state=0).fit(X)
            X = km.cluster_centers_[km.labels_]
        self.idx, self.X = idx, X

    def __call__(self, facts):
        return self.X[[self.idx[f["subject"]] for f in facts]]


def random_codes(facts, k=512):
    out = np.zeros((len(facts), k))
    for i, f in enumerate(facts):
        out[i] = np.random.default_rng(int(u01(f["subject"], "rand") * 2 ** 31)).standard_normal(k)
    return out


def procrustes(A, B, scale="full"):
    """Orthogonal (semi-orthogonal) Procrustes rotation + one global scale, on centered data."""
    muA, muB = A.mean(0), B.mean(0)
    Ac, Bc = A - muA, B - muB
    U, S, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R = U @ Vt  # d_B x k
    s = np.linalg.norm(Bc) / np.linalg.norm(Ac) if scale == "full" else np.linalg.norm(Bc @ R) / np.linalg.norm(Ac)
    return muA, muB, R, s


def fit_map(A, B, scale="full"):
    muA, muB, R, s = procrustes(A, B, scale)
    return lambda Z: muB + s * (Z - muA) @ R.T


def fit_ridge(A, B, alpha):
    """Ridge regression A -> B (relative penalty alpha * mean eigenvalue), predictions rescaled to the recipient's
    centered spread (Plato's Key: rescaling makes ridge competitive)."""
    muA, muB = A.mean(0), B.mean(0)
    Ac, Bc = A - muA, B - muB
    G = Ac.T @ Ac
    W = np.linalg.solve(G + alpha * np.trace(G) / len(G) * np.eye(len(G)), Ac.T @ Bc)
    s = np.linalg.norm(Bc) / np.linalg.norm(Ac @ W)
    return lambda Z: muB + s * (Z - muA) @ W


def make_pairs(facts, ids, seed):
    """For each fact f in ids: a donor fact g, same relation, different subject and answer."""
    rng = random.Random(seed)
    by_rel = {}
    for i in ids:
        by_rel.setdefault(facts[i]["relation"], []).append(i)
    pairs = []
    for rel in sorted(by_rel):
        pool = by_rel[rel]
        for i in pool:
            cand = [j for j in pool if facts[j]["subject"] != facts[i]["subject"]
                    and norm(facts[j]["object"]) != norm(facts[i]["object"])]
            if cand:
                pairs.append((i, rng.choice(cand)))
    return pairs


def substitutes(facts, pairs, ids, seed):
    """For each pair (f, g): a substitute h from the same split and relation, subject different from f's and g's,
    answer different from both. Swapping h's vector while scoring g's answer measures within-relation answer
    specificity (not unique entity identification: h differs in answer and identity together)."""
    rng = random.Random(seed)
    by_rel = {}
    for i in ids:
        by_rel.setdefault(facts[i]["relation"], []).append(i)
    out = []
    for f, g in pairs:
        bad_s = {facts[f]["subject"], facts[g]["subject"]}
        bad_a = {norm(facts[f]["object"]), norm(facts[g]["object"])}
        cand = [h for h in by_rel[facts[g]["relation"]]
                if facts[h]["subject"] not in bad_s and norm(facts[h]["object"]) not in bad_a]
        out.append(rng.choice(cand) if cand else None)
    return out


def eval_sets(statics=(), models=("qwen", "smol"), mode="fewshot", seed=0, limit_val=None, limit_test=None):
    """Facts, evaluation universe (both LLMs recall under `mode`, not a demo, subject covered by every static donor),
    subject-disjoint splits (hash salt depends on seed) and swap pairs. Independent of which model is recipient."""
    facts = load()
    if mode == "zeroshot":
        for f in facts:
            f["prefix"] = ""
    rec = {m: json.load(open(os.path.join(llm_dir(mode), m, "recall.json")))["recall"] for m in models}
    cover = set.intersection(*[set(load_static(n)[0]) for n in statics]) if statics else None
    universe = [i for i, f in enumerate(facts) if all(rec[m][i] for m in models) and not f["demo"]
                and (cover is None or f["subject"] in cover)]
    split = {s: [i for i in universe if split_of(facts[i]["subject"], seed) == s] for s in ("train", "val", "test")}
    sfx = "" if seed == 0 else f"#{seed}"
    pairs = {s: make_pairs(facts, split[s], seed=s + sfx) for s in ("val", "test")}
    for s, lim in (("val", limit_val), ("test", limit_test)):
        if lim:
            pairs[s] = random.Random(1).sample(pairs[s], min(lim, len(pairs[s])))
    subst = {s: substitutes(facts, pairs[s], split[s], seed="subst" + s + sfx) for s in pairs}
    return facts, universe, split, pairs, subst


class Exp:
    def __init__(self, recipient, donor, statics=(), mode="fewshot", seed=0, limit_val=None, limit_test=None):
        self.rname, self.dname, self.mode, self.seed = recipient, donor, mode, seed
        self.facts, self.universe, self.split, self.pairs, self.subst = eval_sets(
            statics, (recipient, donor), mode, seed, limit_val, limit_test)
        self.keys = {m: np.load(os.path.join(llm_dir(mode), m, "keys.npy"), mmap_mode="r") for m in (recipient, donor)}
        bare_p = os.path.join(DATA, "llm", donor, "keys_bare.npy")
        self.bare = np.load(bare_p, mmap_mode="r") if os.path.exists(bare_p) else None
        if self.bare is not None:
            subs = json.load(open(os.path.join(DATA, "llm", donor, "bare_subjects.json"), encoding="utf8"))
            self.bare_idx = {s: i for i, s in enumerate(subs)}
        self.n_layers = {m: self.keys[m].shape[1] - 1 for m in self.keys}
        self.lm = LM(MODELS[recipient])

    def info(self):
        return {"recipient": self.rname, "llm_donor": self.dname, "mode": self.mode, "seed": self.seed,
                "n_layers": self.n_layers, "universe": len(self.universe),
                **{f"n_{s}": len(v) for s, v in self.split.items()},
                **{f"pairs_{s}": len(v) for s, v in self.pairs.items()}}

    def K(self, model, layer, ids):
        return np.asarray(self.keys[model][ids, layer, :], dtype=np.float64)

    def transfer(self, split, layer, vec_fn, subst=False):
        """vec_fn(g_ids) -> recipient-space vectors for donor facts. Returns (acc, retained, per-pair hits).
        subst=True: swap in the substitute h's vector but still score g's answer (pairs without a substitute
        are dropped); per-pair hits on h's answer are returned as a fourth value."""
        pairs = self.pairs[split]
        hs = self.subst[split] if subst else [p[1] for p in pairs]
        keep = [k for k, h in enumerate(hs) if h is not None]
        f_ids, g_ids, src = [pairs[k][0] for k in keep], [pairs[k][1] for k in keep], [hs[k] for k in keep]
        V = vec_fn(src)
        prompts = [self.facts[i] for i in f_ids]
        answers = [self.facts[j]["object"] for j in g_ids]
        alts = [self.facts[j]["object"] for j in src]
        max_new = min(12, 2 + max(len(self.lm.tok(" " + a)["input_ids"]) for a in answers + alts))
        gens = self.lm.generate(prompts, layer=layer, vectors=V, max_new=max_new)
        hits = [matches(g, a) for g, a in zip(gens, answers)]
        kept = [matches(g, self.facts[i]["object"]) for g, i in zip(gens, f_ids)]
        if subst:
            return float(np.mean(hits)), float(np.mean(kept)), hits, [matches(g, a) for g, a in zip(gens, alts)]
        return float(np.mean(hits)), float(np.mean(kept)), hits

    # ---- donor -> vec_fn builders (map fit on train facts at recipient layer lB) ----
    def self_swap(self, lB):
        return lambda g: self.K(self.rname, lB, g)

    def _fit(self, A, B, ridge):
        return fit_map(A, B) if ridge is None else fit_ridge(A, B, ridge)

    def llm(self, lA, lB, shuffle=False, pca=None, ridge=None):
        tr = self.split["train"]
        A, B = self.K(self.dname, lA, tr), self.K(self.rname, lB, tr)
        if shuffle:
            A = A[np.random.default_rng(0).permutation(len(A))]
        if pca:
            return self._pca_map(A, B, pca, lambda g: self.K(self.dname, lA, g))
        m = self._fit(A, B, ridge)
        return lambda g: m(self.K(self.dname, lA, g))

    def llm_bare(self, lA, lB):
        """Donor LLM key of the subject after a neutral "Topic: " (no relation context, no demonstrations)."""
        def D(ids):
            rows = [self.bare_idx[self.facts[i]["subject"]] for i in ids]
            return np.asarray(self.bare[rows, lA, :], dtype=np.float64)
        tr = self.split["train"]
        m = fit_map(D(tr), self.K(self.rname, lB, tr))
        return lambda g: m(D(g))

    def _pca_map(self, A, B, k, donor_fn):
        muA, muB = A.mean(0), B.mean(0)
        PA = np.linalg.svd(A - muA, full_matrices=False)[2][:k].T
        PB = np.linalg.svd(B - muB, full_matrices=False)[2][:k].T
        m = fit_map((A - muA) @ PA, (B - muB) @ PB)
        return lambda g: muB + m((donor_fn(g) - muA) @ PA) @ PB.T

    def static(self, donor, lB, ridge=None):
        tr = self.split["train"]
        A, B = donor([self.facts[i] for i in tr]), self.K(self.rname, lB, tr)
        m = self._fit(A, B, ridge)
        return lambda g: m(donor([self.facts[i] for i in g]))

    def centroid(self, lB):
        """Type-only control: the recipient's mean train key of the donor fact's relation (no entity identity)."""
        tr = self.split["train"]
        B = self.K(self.rname, lB, tr)
        rel = np.array([self.facts[i]["relation"] for i in tr])
        mu = {r: B[rel == r].mean(0) for r in set(rel.tolist())}
        glob = B.mean(0)
        return lambda g: np.stack([mu.get(self.facts[i]["relation"], glob) for i in g])

    def random(self, lB, k=512):
        tr = self.split["train"]
        m = fit_map(random_codes([self.facts[i] for i in tr], k), self.K(self.rname, lB, tr))
        return lambda g: m(random_codes([self.facts[i] for i in g], k))


def bootstrap(hits, n=2000):
    h = np.asarray(hits, float)
    rng = np.random.default_rng(0)
    bs = h[rng.integers(0, len(h), (n, len(h)))].mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def log(run, msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(os.path.join(run, "log.txt"), "a", encoding="utf8") as f:
        f.write(line + "\n")
    tmp = os.path.join(run, "status.json.tmp")
    json.dump({"last": msg[:300], "heartbeat": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "phase": "completed" if msg == "completed" else "running"}, open(tmp, "w"))
    os.replace(tmp, os.path.join(run, "status.json"))


def grid(spec, n, fracs):
    if spec != "auto":
        return [int(x) for x in spec.split(",")]
    return sorted({max(1, min(n, round(f * n))) for f in fracs})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipient", default="qwen")
    ap.add_argument("--donor", default=None, help="LLM donor (default: the other of qwen/smol)")
    ap.add_argument("--mode", default="fewshot", choices=["fewshot", "zeroshot"])
    ap.add_argument("--seed", type=int, default=0, help="split seed (0 = original split)")
    ap.add_argument("--statics", nargs="*", default=[])
    ap.add_argument("--require", nargs="*", default=None, help="static donors defining coverage universe")
    ap.add_argument("--layers", default="auto")
    ap.add_argument("--donor-layers", default="auto")
    ap.add_argument("--ks", default="256,512")
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--limit-test", type=int, default=None)
    ap.add_argument("--pca", default="")
    ap.add_argument("--no-bare", action="store_true")
    ap.add_argument("--no-ablations", action="store_true", help="skip k-means and fixed-dimension ablations")
    ap.add_argument("--ridge", action="store_true", help="ridge-regression map baseline at the selected configs")
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    donor = a.donor or {"qwen": "smol", "smol": "qwen"}[a.recipient]
    run = os.path.join(ROOT, "runs", f"exp_{a.recipient}_{a.tag}")
    os.makedirs(run, exist_ok=True)
    res_p = os.path.join(run, "results.json")
    R = json.load(open(res_p)) if os.path.exists(res_p) else {"val": {}, "test": {}}
    E = Exp(a.recipient, donor, a.require if a.require is not None else a.statics, a.mode, a.seed,
            a.limit_val, a.limit_test)
    if "pairs" in R:
        assert [list(p) for p in R["pairs"]["test"]] == [list(p) for p in E.pairs["test"]], "evaluation set changed"
    R["info"] = {**E.info(), "statics": a.statics}
    R["pairs"] = {s: E.pairs[s] for s in ("val", "test")}
    R["substitutes"] = {s: E.subst[s] for s in ("val", "test")}
    log(run, json.dumps(R["info"]))
    LB = grid(a.layers, E.n_layers[a.recipient], [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6])
    LA = grid(a.donor_layers, E.n_layers[donor], [0.3, 0.4, 0.5, 0.6, 0.7])
    ks = [int(x) for x in a.ks.split(",")]
    log(run, f"recipient layers {LB}; donor layers {LA}")

    def save():
        json.dump(R, open(res_p + ".tmp", "w"), indent=1)
        os.replace(res_p + ".tmp", res_p)

    def val(key, layer, fn):
        if key not in R["val"]:
            acc, kept, _ = E.transfer("val", layer, fn)
            R["val"][key] = acc
            save()
            log(run, f"val {key} acc={acc:.3f} kept={kept:.3f}")
        return R["val"][key]

    def test(name, layer, fn, cfg):
        if name in R["test"]:
            return
        acc, kept, hits = E.transfer("test", layer, fn)
        R["test"][name] = {"acc": acc, "ci95": bootstrap(hits), "orig_kept": kept, "cfg": cfg, "hits": hits}
        save()
        log(run, f"TEST {name} acc={acc:.3f} ci={R['test'][name]['ci95']} kept={kept:.3f} cfg={cfg}")

    def test_subst(name, layer, fn, cfg):
        key = name + "_same_relation_substitute"
        if key in R["test"]:
            return
        acc, kept, hits, alt = E.transfer("test", layer, fn, subst=True)
        R["test"][key] = {"acc": acc, "ci95": bootstrap(hits), "orig_kept": kept, "cfg": cfg, "hits": hits,
                          "substitute_answer_acc": float(np.mean(alt)), "substitute_hits": alt, "subst": True}
        save()
        log(run, f"TEST {key} acc(g answer)={acc:.3f} acc(h answer)={np.mean(alt):.3f} kept={kept:.3f} cfg={cfg}")

    def best(prefix):
        c = {k: v for k, v in R["val"].items() if k.startswith(prefix + "|")}
        k = max(c, key=c.get)
        return k, c[k]

    def ridge_test(name, layer, make, cfg):
        """make(alpha) -> vec_fn. Alpha chosen on validation at the rotation's selected configuration."""
        for al in RIDGE_ALPHAS:
            val(f"{name}ridge|{cfg}|{al}", layer, make(al))
        k, _ = best(f"{name}ridge|{cfg}")
        test(name + "_ridge", layer, make(float(k.rsplit("|", 1)[1])), k)

    for lb in LB:
        val(f"self|{lb}", lb, E.self_swap(lb))
    k, _ = best("self")
    lb = int(k.split("|")[1])
    test("self_swap", lb, E.self_swap(lb), k)
    for lb in LB:
        val(f"random|{lb}", lb, E.random(lb))
    k, _ = best("random")
    lb = int(k.split("|")[1])
    test("random_codes", lb, E.random(lb), k)
    for lb in LB:
        val(f"centroid|{lb}", lb, E.centroid(lb))
    k, _ = best("centroid")
    lb = int(k.split("|")[1])
    test("relation_centroid", lb, E.centroid(lb), k)

    # LLM donor
    for la in LA:
        for lb in LB:
            val(f"llm|{la}|{lb}", lb, E.llm(la, lb))
    k, _ = best("llm")
    la, lb = int(k.split("|")[1]), int(k.split("|")[2])
    test("llm_donor", lb, E.llm(la, lb), k)
    test("llm_donor_shuffled_rotation", lb, E.llm(la, lb, shuffle=True), k)
    test_subst("llm_donor", lb, E.llm(la, lb), k)
    if a.ridge:
        ridge_test("llm_donor", lb, lambda al, la=la, lb=lb: E.llm(la, lb, ridge=al), f"{la}|{lb}")
    for p in [int(x) for x in a.pca.split(",") if x]:
        test(f"llm_donor_pca{p}", lb, E.llm(la, lb, pca=p), k)
    if not a.no_bare and E.bare is not None:
        for la in LA:
            for lb in LB:
                val(f"llmbare|{la}|{lb}", lb, E.llm_bare(la, lb))
        k, _ = best("llmbare")
        la, lb = int(k.split("|")[1]), int(k.split("|")[2])
        test("llm_donor_bare_subject", lb, E.llm_bare(la, lb), k)
        test_subst("llm_donor_bare_subject", lb, E.llm_bare(la, lb), k)

    # static donors
    for name in a.statics:
        dim = load_static(name)[1].shape[1]
        for kk in [k for k in ks if k <= dim] or [dim]:
            don = Static(name, kk)
            for lb in LB:
                val(f"{name}@{kk}|{lb}", lb, E.static(don, lb))
        cands = {k: v for k, v in R["val"].items() if k.startswith(name + "@")}
        k = max(cands, key=cands.get)
        kk, lb = int(k.split("|")[0].split("@")[1]), int(k.split("|")[1])
        test(name, lb, E.static(Static(name, kk), lb), k)
        test(name + "_shuffled_entities", lb, E.static(Static(name, kk, shuffle=True), lb), k)
        test_subst(name, lb, E.static(Static(name, kk), lb), k)
        if a.ridge:
            ridge_test(name, lb, lambda al, kk=kk, lb=lb: E.static(Static(name, kk), lb, ridge=al), f"{kk}|{lb}")
        if not a.no_ablations:
            test(name + "_kmeans64", lb, E.static(Static(name, kk, clusters=64), lb), k)
            for p in [int(x) for x in a.pca.split(",") if x]:
                if p <= dim:
                    test(f"{name}_k{p}", lb, E.static(Static(name, p), lb), f"{name}@{p}|{lb}")
    log(run, "completed")


if __name__ == "__main__":
    main()
