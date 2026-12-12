"""Aggregate all runs into paper tables (LaTeX), figures (PDF) and a summary JSON.

Statistics per (run, donor) on test swaps:
  micro (pair mean), donor-clustered bootstrap CI, macro over relations with >= 5 swaps, high-cardinality subset
  (relations with >= 10 distinct donor answers), seen/unseen split (donor answer present / absent among the
  relation's training answers, i.e. among the facts the map was fit on).
Writes paper/tables/*.tex, paper/figures/*.pdf, paper/summary.json.
"""
import collections
import json
import os

import numpy as np

from facts import ROOT
from lm import norm

PAPER = os.path.join(ROOT, "paper")
MIN_REL, HI_CARD, B = 5, 10, 2000
NAMES = {"qwen": "Qwen2.5-3B", "smol": "SmolLM3-3B", "falcon": "Falcon3-3B"}
DONOR_LABEL = {
    "self_swap": "Self-swap (ceiling)",
    "llm_donor": "Other LLM, in-context key",
    "llm_donor_bare_subject": "Other LLM, subject-only key",
    "text_ppmi": "Wikipedia text PPMI-SVD",
    "wiki_links": "Wikipedia link-graph SVD",
    "kb": "Wikidata SVD",
    "kb_nobench": "Wikidata SVD, benchmark properties removed",
    "glove": "GloVe 6B (mean of word vectors)",
    "relation_centroid": "Relation centroid (type only)",
    "random_codes": "Random codes",
}
GD = {"self_swap": "--", "llm_donor": "yes", "llm_donor_bare_subject": "yes", "text_ppmi": "no", "wiki_links": "no",
      "kb": "no", "kb_nobench": "no", "glove": "shallow", "relation_centroid": "--", "random_codes": "--"}
STATICS = ["text_ppmi", "wiki_links", "kb", "kb_nobench", "glove"]


def load_run(name):
    p = os.path.join(ROOT, "runs", name, "results.json")
    if not os.path.exists(p):
        return None
    R = json.load(open(p))
    if "seed" not in R["info"]:  # runs created before the info fields existed
        R["info"].update({"mode": "fewshot", "seed": 0, "statics": STATICS})
    for extra in ("dark", "probe"):
        q = os.path.join(ROOT, "runs", name, extra + ".json")
        R[extra] = json.load(open(q)) if os.path.exists(q) else None
    return R


class Stats:
    def __init__(self, R):
        I = R["info"]
        self.R, P = R, R["pairs"]["test"]
        from experiment import eval_sets  # rebuild the run's train split (the universe is not stored)
        facts, _, split, _, _ = eval_sets(I["statics"], (I["recipient"], I["llm_donor"]), I["mode"], I["seed"])
        self.rel = np.array([facts[i]["relation"] for i, _ in P])
        ans = np.array([norm(facts[j]["object"]) for _, j in P])
        cnt = collections.Counter(self.rel.tolist())
        self.rels = [r for r, n in cnt.items() if n >= MIN_REL]
        card = {r: len(set(ans[self.rel == r].tolist())) for r in cnt}
        self.hi = np.array([card[r] >= HI_CARD for r in self.rel])
        train_ans = collections.defaultdict(set)
        for i in split["train"]:
            train_ans[facts[i]["relation"]].add(norm(facts[i]["object"]))
        self.unseen = np.array([a not in train_ans[r] for a, r in zip(ans, self.rel)])
        dsub = [facts[j]["subject"] for _, j in P]
        cid = {s: i for i, s in enumerate(sorted(set(dsub)))}
        self.c = np.array([cid[s] for s in dsub])
        C = len(cid)
        rng = np.random.default_rng(0)
        self.W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(B)])
        self.C = C

    def hits(self, donor):
        t = self.R["test"].get(donor)
        return None if t is None else np.asarray(t["hits"], float)

    def boot(self, h, mask=None):
        m = np.ones(len(h), bool) if mask is None else mask
        n = self.W @ np.bincount(self.c[m], minlength=self.C)
        return (self.W @ np.bincount(self.c[m], weights=h[m], minlength=self.C)) / n

    def row(self, donor):
        h = self.hits(donor)
        if h is None:
            return None
        bs = self.boot(h)
        return {"micro": h.mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                "macro": np.mean([h[self.rel == r].mean() for r in self.rels]), "hicard": h[self.hi].mean(),
                "seen": h[~self.unseen].mean(), "unseen": h[self.unseen].mean(), "n": len(h),
                "n_unseen": int(self.unseen.sum()), "cfg": self.R["test"][donor]["cfg"]}

    def diff(self, a, b, mask=None):
        ha, hb = self.hits(a), self.hits(b)
        m = np.ones(len(ha), bool) if mask is None else mask
        d = self.boot(ha, m) - self.boot(hb, m)
        return {"d": ha[m].mean() - hb[m].mean(), "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5)}


def f3(x):
    return "--" if x is None else f"{x:.3f}"


def pair_title(R):
    I = R["info"]
    return f"{NAMES[I['llm_donor']]} $\\rightarrow$ {NAMES[I['recipient']]}"


def write(name, text):
    os.makedirs(os.path.join(PAPER, "tables"), exist_ok=True)
    open(os.path.join(PAPER, "tables", name), "w", encoding="utf8").write(text)


def main_table(runs, S, fname="main.tex"):
    """Ladder for the two main directions."""
    order = ["self_swap", "llm_donor", "llm_donor_bare_subject", "text_ppmi", "wiki_links", "kb", "kb_nobench",
             "glove", "relation_centroid", "random_codes"]
    cols = [r for r in runs if r in S]
    lines = [r"\begin{tabular}{lc" + "cccc" * len(cols) + "}", r"\toprule",
             r" & & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{pair_title(S[r].R)}}}" for r in cols) + r" \\",
             " ".join(rf"\cmidrule(lr){{{3 + 4 * k}-{6 + 4 * k}}}" for k in range(len(cols))),
             r"Donor & GD & " + " & ".join(["micro & 95\\% CI & macro & hi-card"] * len(cols)) + r" \\", r"\midrule"]
    for d in order:
        cells = []
        for r in cols:
            x = S[r].row(d)
            cells += ["--"] * 4 if x is None else [f3(x["micro"]), f"{x['lo']:.2f}--{x['hi']:.2f}", f3(x["macro"]),
                                                    f3(x["hicard"])]
        lines.append(f"{DONOR_LABEL[d]} & {GD[d]} & " + " & ".join(cells) + r" \\")
        if d in ("llm_donor_bare_subject", "glove"):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(fname, "\n".join(lines))


def controls_table(runs, S):
    lines = [r"\begin{tabular}{l" + "cc" * len(runs) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{pair_title(S[r].R)}}}" for r in runs) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(runs))),
             "Donor & " + " & ".join(["LLM donor", "text PPMI-SVD"] * len(runs)) + r" \\", r"\midrule"]

    def get(r, key):
        t = S[r].R["test"].get(key)
        return None if t is None else t["acc"]
    rows = [("As selected (rotation)", "llm_donor", "text_ppmi"),
            ("Ridge regression map, rescaled", "llm_donor_ridge", "text_ppmi_ridge"),
            ("Entity-shuffled donor / shuffled rotation", "llm_donor_shuffled_rotation", "text_ppmi_shuffled_entities"),
            ("64-code k-means compression", None, "text_ppmi_kmeans64"),
            ("Top 256 components", "llm_donor_pca256", "text_ppmi_k256"),
            ("Top 64 components", "llm_donor_pca64", "text_ppmi_k64"),
            ("Top 16 components", "llm_donor_pca16", "text_ppmi_k16")]
    for label, a, b in rows:
        cells = []
        for r in runs:
            cells += [f3(get(r, a)) if a else "--", f3(get(r, b))]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    for label, key in (("Same-relation substitute $\\to$ intended answer", "acc"),
                       ("Same-relation substitute $\\to$ its own answer", "substitute_answer_acc")):
        cells = []
        for r in runs:
            for d in ("llm_donor", "text_ppmi"):
                t = S[r].R["test"].get(d + "_same_relation_substitute")
                cells.append(f3(t[key]) if t else "--")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("controls.tex", "\n".join(lines))


def seen_table(runs, S):
    donors = ["self_swap", "llm_donor", "llm_donor_bare_subject", "text_ppmi", "wiki_links", "kb", "glove",
              "random_codes"]
    lines = [r"\begin{tabular}{l" + "ccc" * len(runs) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{pair_title(S[r].R)}}}" for r in runs) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 3 * k}-{4 + 3 * k}}}" for k in range(len(runs))),
             "Donor & " + " & ".join([r"seen & unseen & probe"] * len(runs)) + r" \\", r"\midrule"]
    for d in donors:
        cells = []
        for r in runs:
            x = S[r].row(d)
            pr = (S[r].R.get("probe") or {}).get(d if d != "self_swap" else "recipient_own_key")
            cells += ["--"] * 2 if x is None else [f3(x["seen"]), f3(x["unseen"])]
            cells.append(f3(pr["acc_seen"]) if pr else "--")
        lines.append(f"{DONOR_LABEL[d]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("seen.tex", "\n".join(lines))


def robustness_table(groups, S):
    """groups: list of (label, [run names]); cells: micro (mean over runs, with min--max if >1 run)."""
    donors = ["self_swap", "llm_donor", "text_ppmi", "wiki_links", "kb", "random_codes"]
    lines = [r"\begin{tabular}{l" + "c" * len(groups) + "}", r"\toprule",
             "Donor & " + " & ".join(g[0] for g in groups) + r" \\", r"\midrule"]
    for d in donors:
        cells = []
        for _, rs in groups:
            v = [S[r].row(d)["micro"] for r in rs if r in S and S[r].row(d) is not None]
            cells.append("--" if not v else f3(v[0]) if len(v) == 1 else f"{np.mean(v):.3f} ({min(v):.2f}--{max(v):.2f})")
        lines.append(f"{DONOR_LABEL[d]} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    for label, a, b in (("PPMI $-$ LLM donor (micro)", "text_ppmi", "llm_donor"),):
        cells = []
        for _, rs in groups:
            v = [S[r].diff(a, b)["d"] for r in rs if r in S and S[r].hits(a) is not None]
            cells.append("--" if not v else f"{np.mean(v):+.3f}")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines.append(r"Test swaps per run & " + " & ".join(
        "/".join(str(len(S[r].R["pairs"]["test"])) for r in rs if r in S) or "--" for _, rs in groups) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("robustness.tex", "\n".join(lines))


def linear_table(runs, S):
    """Transfer accuracy conditioned on whether a per-relation linear probe decodes the donor subject's answer from
    the same representation, and the per-swap agreement between the two."""
    donors = [("llm_donor", "llm_donor"), ("text_ppmi", "text_ppmi"), ("wiki_links", "wiki_links"), ("kb", "kb"),
              ("self_swap", "recipient_own_key")]
    ok = [r for r in runs if S[r].R.get("probe") and "hits" in S[r].R["probe"]["llm_donor"]]
    lines = [r"\begin{tabular}{l" + "ccc" * len(ok) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{pair_title(S[r].R)}}}" for r in ok) + r" \\",
             " ".join(rf"\cmidrule(lr){{{2 + 3 * k}-{4 + 3 * k}}}" for k in range(len(ok))),
             "Donor & " + " & ".join([r"probe \checkmark & probe $\times$ & agree"] * len(ok)) + r" \\", r"\midrule"]
    out = {}
    for d, pk in donors:
        cells = []
        for r in ok:
            P = S[r].R["probe"][pk]
            ph = dict(zip(P["test_ids"], P["hits"]))
            h = S[r].hits(d)
            p = np.array([ph[j] for _, j in S[r].R["pairs"]["test"]], bool)
            row = {"given_probe": float(h[p].mean()), "given_no_probe": float(h[~p].mean()),
                   "agree": float((p == (h > 0)).mean()), "n_probe": int(p.sum())}
            out.setdefault(r, {})[d] = row
            cells += [f3(row["given_probe"]), f3(row["given_no_probe"]), f3(row["agree"])]
        lines.append(f"{DONOR_LABEL[d]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("linear.tex", "\n".join(lines))
    return out


def dark_table(runs, S):
    donors = ["llm_donor", "llm_donor_bare_subject", "text_ppmi", "wiki_links", "kb", "kb_nobench", "glove",
              "random_codes", "text_ppmi_shuffled_entities"]
    label = {**DONOR_LABEL, "text_ppmi_shuffled_entities": "Text PPMI-SVD, entities shuffled"}
    ok = [r for r in runs if S[r].R.get("dark")]
    lines = [r"\begin{tabular}{l" + "c" * len(ok) + "}", r"\toprule",
             "Donor & " + " & ".join(pair_title(S[r].R) for r in ok) + r" \\", r"\midrule"]
    for d in donors:
        cells = []
        for r in ok:
            D = S[r].R["dark"]
            v = D["donors"].get(d)
            cells.append("--" if v is None else f"{v['recovered']}/{D['dark']} ({v['rate']:.2f})")
        lines.append(f"{label[d]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("dark.tex", "\n".join(lines))


def dims_figure(runs, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = [16, 64, 256, 512]
    fig, axes = plt.subplots(1, len(runs), figsize=(3.4 * len(runs), 3.0), sharey=True)
    for ax, r in zip(np.atleast_1d(axes), runs):
        T = S[r].R["test"]
        for key, lab, mk in (("llm_donor_pca{}", "LLM donor (top-k PCs)", "o"),
                             ("text_ppmi_k{}", "Text PPMI-SVD (top-k dims)", "s"),
                             ("wiki_links_k{}", "Link-graph SVD", "^"), ("kb_k{}", "Wikidata SVD", "v")):
            y = [T.get(key.format(k), {}).get("acc") for k in ks]
            if all(v is not None for v in y):
                ax.plot(ks, y, marker=mk, label=lab)
        ax.axhline(T["self_swap"]["acc"], ls="--", c="gray", lw=1, label="self-swap")
        ax.axhline(T["random_codes"]["acc"], ls=":", c="gray", lw=1, label="random codes")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("dimensions k")
        ax.set_title(pair_title(S[r].R).replace("$\\rightarrow$", "→"), fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("test transfer accuracy")
    h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=7, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    os.makedirs(os.path.join(PAPER, "figures"), exist_ok=True)
    fig.savefig(os.path.join(PAPER, "figures", "dims.pdf"))


def trainsize_figure(runs, S):
    """Test transfer against the number of training facts the map is fit on (subsample draw 0; the rightmost point
    is the full run)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ok = [r for r in runs if os.path.exists(os.path.join(ROOT, "runs", r, "trainsize.json"))]
    if not ok:
        return None
    fig, axes = plt.subplots(1, len(ok), figsize=(3.4 * len(ok), 3.0), sharey=True)
    out = {}
    for ax, r in zip(np.atleast_1d(axes), ok):
        TS = json.load(open(os.path.join(ROOT, "runs", r, "trainsize.json")))
        T = S[r].R["test"]
        for d, mk in (("llm_donor", "o"), ("text_ppmi", "s"), ("wiki_links", "^"), ("kb", "v")):
            pts = collections.defaultdict(list)
            for k, v in TS.items():
                dd, n, draw = k.split("|")
                if dd == d and draw == "0":
                    pts[int(n)].append((v["n_train"], v["acc"]))
            xs = sorted(pts)
            x = [np.mean([a for a, _ in pts[n]]) for n in xs] + [S[r].R["info"]["n_train"]]
            y = [np.mean([b for _, b in pts[n]]) for n in xs] + [T[d]["acc"]]
            out.setdefault(r, {})[d] = list(zip(x, y))
            ax.plot(x, y, marker=mk, label=DONOR_LABEL[d])
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks([250, 500, 1000, 2000], ["250", "500", "1000", "2000"])
        ax.set_xlabel("training facts for the map")
        ax.set_title(pair_title(S[r].R).replace("$\\rightarrow$", "→"), fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("test transfer accuracy")
    h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=7, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(os.path.join(PAPER, "figures", "trainsize.pdf"))
    return out


def relation_figure(runs, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(runs), figsize=(3.6 * len(runs), 3.4), sharey=True)
    for ax, r in zip(np.atleast_1d(axes), runs):
        st = S[r]
        rels = sorted(st.rels, key=lambda q: -(st.rel == q).sum())
        x = np.arange(len(rels))
        for k, (d, lab) in enumerate((("llm_donor", "LLM donor"), ("text_ppmi", "Text PPMI-SVD"),
                                      ("relation_centroid", "Relation centroid"))):
            h = st.hits(d)
            ax.barh(x + 0.27 * k, [h[st.rel == q].mean() for q in rels], height=0.27, label=lab)
        ax.set_yticks(x + 0.27, [f"{q.replace('_', ' ')} ({(st.rel == q).sum()})" for q in rels], fontsize=6)
        ax.invert_yaxis()
        ax.set_xlabel("test transfer accuracy")
        ax.set_title(pair_title(st.R).replace("$\\rightarrow$", "→"), fontsize=9)
    np.atleast_1d(axes)[-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(PAPER, "figures", "relations.pdf"))


def main():
    names = ["exp_qwen_main", "exp_smol_main", "exp_qwen_xfalcon", "exp_falcon_xfalcon",
             "exp_qwen_seed1", "exp_smol_seed1", "exp_qwen_seed2", "exp_smol_seed2", "exp_qwen_zs", "exp_smol_zs",
             "exp_falcon_zs"]
    S = {}
    for n in names:
        R = load_run(n)
        if R is not None and "self_swap" in R["test"]:
            S[n] = Stats(R)
    main_runs = [r for r in ("exp_qwen_main", "exp_smol_main") if r in S]
    main_table(main_runs, S)
    falcon_runs = [r for r in ("exp_qwen_xfalcon", "exp_falcon_xfalcon") if r in S]
    if falcon_runs:
        main_table(falcon_runs, S, "main_falcon.tex")
    controls_table(main_runs + falcon_runs, S)
    seen_table(main_runs + [r for r in ("exp_qwen_xfalcon", "exp_falcon_xfalcon") if r in S], S)
    groups = [("Smol$\\to$Qwen, 3 splits", ["exp_qwen_main", "exp_qwen_seed1", "exp_qwen_seed2"]),
              ("Qwen$\\to$Smol, 3 splits", ["exp_smol_main", "exp_smol_seed1", "exp_smol_seed2"]),
              ("Qwen$\\to$Falcon", ["exp_falcon_xfalcon"]), ("Falcon$\\to$Qwen", ["exp_qwen_xfalcon"])]
    zs = [r for r in ("exp_falcon_zs", "exp_qwen_zs", "exp_smol_zs") if r in S]
    short = {"qwen": "Qwen", "smol": "Smol", "falcon": "Falcon"}
    groups += [(f"{short[S[r].R['info']['llm_donor']]}$\\to${short[S[r].R['info']['recipient']]}, zero-shot", [r])
               for r in zs]
    robustness_table(groups, S)
    dark_table([r for r in ("exp_qwen_main", "exp_smol_main", "exp_qwen_xfalcon", "exp_falcon_xfalcon") if r in S], S)
    lin = linear_table(main_runs + [r for r in ("exp_qwen_xfalcon", "exp_falcon_xfalcon") if r in S], S)
    dims_figure(main_runs, S)
    relation_figure(main_runs, S)
    ts = trainsize_figure(main_runs, S) or {}
    summary = {}
    for n, st in S.items():
        summary[n] = {"info": st.R["info"],
                      "rows": {d: {k: (float(v) if isinstance(v, (float, np.floating)) else v)
                                   for k, v in (st.row(d) or {}).items()} for d in st.R["test"]
                               if not st.R["test"][d].get("subst")},
                      "diff_vs_llm": {d: {k: {q: float(v) for q, v in st.diff(d, "llm_donor", m).items()}
                                          for k, m in (("all", None), ("hicard", st.hi), ("seen", ~st.unseen),
                                                       ("unseen", st.unseen))}
                                      for d in st.R["info"]["statics"] + ["llm_donor_bare_subject"]
                                      if st.hits(d) is not None and st.hits("llm_donor") is not None},
                      "subst": {d: {"own": st.R["test"][d.replace("_same_relation_substitute", "")]["acc"],
                                    "sub": v["acc"], "sub_own_answer": v["substitute_answer_acc"]}
                                for d, v in st.R["test"].items() if v.get("subst")},
                      "dark": st.R.get("dark") and {"candidates": st.R["dark"]["candidates"],
                                                    "dark": st.R["dark"]["dark"]},
                      "probe": st.R.get("probe") and {d: {k: v for k, v in p.items() if k not in ("hits", "test_ids")}
                                                      for d, p in st.R["probe"].items()},
                      "probe_vs_transfer": lin.get(n), "trainsize": ts.get(n)}
    json.dump(summary, open(os.path.join(PAPER, "summary.json"), "w"), indent=1)
    print("aggregated:", ", ".join(S))


if __name__ == "__main__":
    main()
