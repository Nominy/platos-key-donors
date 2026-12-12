"""Build static (context-free, per-subject) donor vectors. No gradient descent anywhere except `glove`.

text  : Wikipedia mention-window counts (subject x word) -> PPMI (cds 0.75) -> truncated SVD
graph : Wikipedia hyperlink neighbourhood (subject page x {in-linking pages, out-link targets}) -> PPMI -> SVD
kb    : Wikidata truthy item-valued statements (subject x (property, value) and property) -> PPMI -> SVD
kb_nobench : kb without the properties that encode the benchmark relations
glove : mean of GloVe 6B 300d word vectors of the subject string (shallow, gradient-trained reference)

Every SVD donor: embedding U * S^0.5, rows L2-normalised, columns ordered by singular value.
Output: data/donors/<name>.npz with `subjects` (str) and `X` (float32).
"""
import glob
import json
import os
import re
import sys
import time

import numpy as np
import requests
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd

from facts import DATA, load

OUT = os.path.join(DATA, "donors")
K = 512


def log(m):
    print(time.strftime("%H:%M:%S ") + m, flush=True)


def save(name, subjects, X):
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, name + ".npz"), subjects=np.array(subjects), X=X.astype(np.float32))
    log(f"saved {name}: {X.shape}")


def ppmi_svd(M, k=K, cds=0.75):
    """M: sparse nonnegative counts (rows x features)."""
    M = sp.csr_matrix(M, dtype=np.float64)
    M.eliminate_zeros()
    r = np.asarray(M.sum(1)).ravel()
    c = np.asarray(M.sum(0)).ravel() ** cds
    c = c / c.sum()
    M = M.tocoo()
    # pmi = log( p(i,j) / (p(i) p_cds(j)) ), p(i,j) = n_ij / N, p(i) = r_i / N
    pmi = np.log(M.data) - np.log(r[M.row]) - np.log(c[M.col])
    keep = pmi > 0
    P = sp.csr_matrix((pmi[keep], (M.row[keep], M.col[keep])), shape=M.shape)
    k = min(k, min(P.shape) - 1)
    U, S, _ = randomized_svd(P, k, n_iter=7, random_state=0)
    X = U * np.sqrt(S)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def text(min_mentions=5, min_subjects=3):
    subjects = sorted({f["subject"] for f in load()})
    files = sorted(glob.glob(os.path.join(DATA, "text_counts", "*.npz")))
    assert len(files) == 41, len(files)
    vocab, rows, cols, vals = {}, [], [], []
    mentions = np.zeros(len(subjects), np.int64)
    for f in files:
        z = np.load(f)
        mentions += z["mentions"]
        w = z["word"]
        u, inv = np.unique(w, return_inverse=True)
        ids = np.array([vocab.setdefault(x, len(vocab)) for x in u.tolist()])
        rows.append(z["sid"])
        cols.append(ids[inv])
        vals.append(z["count"])
    M = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(len(subjects), len(vocab))).tocsr()
    M.sum_duplicates()
    df = np.asarray((M > 0).sum(0)).ravel()
    M = M[:, df >= min_subjects]
    keep = np.where(mentions >= min_mentions)[0]
    M = M[keep]
    log(f"text: {len(keep)}/{len(subjects)} subjects with >= {min_mentions} mentions, {M.shape[1]} context words, "
        f"{M.nnz} nonzeros, median mentions {int(np.median(mentions[keep]))}")
    save("text_ppmi", [subjects[i] for i in keep], ppmi_svd(M))


def ents_by_subject():
    return json.load(open(os.path.join(DATA, "entities.json"), encoding="utf8"))


def graph(max_in=20000):
    ents = ents_by_subject()
    pages = sorted({e["page_id"] for e in ents.values()})
    row = {p: i for i, p in enumerate(pages)}
    W = os.path.join(DATA, "wiki")
    out, inn = np.load(os.path.join(W, "out_edges.npy")), np.load(os.path.join(W, "in_edges.npy"))
    out, inn = np.unique(out, axis=0), np.unique(inn, axis=0)
    # cap in-links per entity (deterministic subsample) so a few hubs do not dominate
    rng = np.random.default_rng(0)
    inn = inn[rng.permutation(len(inn))]
    order = np.argsort(inn[:, 0], kind="stable")
    inn = inn[order]
    _, start, cnt = np.unique(inn[:, 0], return_index=True, return_counts=True)
    take = np.concatenate([np.arange(s, s + min(c, max_in)) for s, c in zip(start, cnt)])
    inn = inn[take]
    of, ofi = np.unique(out[:, 1], return_inverse=True)
    inf, infi = np.unique(inn[:, 1], return_inverse=True)
    r = np.concatenate([[row[p] for p in out[:, 0]], [row[p] for p in inn[:, 0]]])
    c = np.concatenate([ofi, len(of) + infi])
    M = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(pages), len(of) + len(inf)))
    df = np.asarray(M.sum(0)).ravel()
    M = M[:, df >= 2]  # features shared by at least two entities
    deg = np.asarray(M.sum(1)).ravel()
    keep = np.where(deg >= 3)[0]
    log(f"graph: {len(out)} out, {len(inn)} in edges; {len(keep)}/{len(pages)} pages with >= 3 shared features; "
        f"{M.shape[1]} features")
    X = ppmi_svd(M[keep])
    page_vec = {pages[i]: X[j] for j, i in enumerate(keep)}
    subs = [s for s, e in ents.items() if e["page_id"] in page_vec]
    save("wiki_links", subs, np.stack([page_vec[ents[s]["page_id"]] for s in subs]))


BENCH_PROPS = {  # properties whose value is the answer of some LRE relation
    "P17", "P131", "P36", "P38", "P37", "P2936", "P495", "P30", "P463", "P361", "P22", "P25", "P103", "P1412",
    "P106", "P1303", "P413", "P641", "P69", "P176", "P178", "P170", "P123", "P287", "P59", "P169", "P159",
}


def kb_fetch():
    ents = ents_by_subject()
    qids = sorted({e["qid"] for e in ents.values()})
    path = os.path.join(DATA, "kb_triples.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf8"):
            done.update(json.loads(line)["batch"])
    todo = [q for q in qids if q not in done]
    S = requests.Session()
    S.headers["User-Agent"] = "platos-key-donors/0.1 (research; non-commercial) python-requests"
    for i in range(0, len(todo), 150):
        batch = todo[i:i + 150]
        q = ("SELECT ?s ?p ?o WHERE { VALUES ?s { " + " ".join("wd:" + x for x in batch) + " } ?s ?p ?o . "
             "FILTER(STRSTARTS(STR(?p), 'http://www.wikidata.org/prop/direct/P')) "
             "FILTER(STRSTARTS(STR(?o), 'http://www.wikidata.org/entity/Q')) }")
        for k in range(8):
            try:
                r = S.post("https://query.wikidata.org/sparql", data={"query": q},
                           headers={"Accept": "application/sparql-results+json"}, timeout=120)
                if r.status_code == 200:
                    break
                log(f"http {r.status_code}")
            except requests.RequestException as e:
                log(f"err {e}")
            time.sleep(min(120, 5 * 2 ** k))
        else:
            raise RuntimeError("sparql failed")
        trip = [(b["s"]["value"].rsplit("/", 1)[1], b["p"]["value"].rsplit("/", 1)[1], b["o"]["value"].rsplit("/", 1)[1])
                for b in r.json()["results"]["bindings"]]
        with open(path, "a", encoding="utf8") as f:
            f.write(json.dumps({"batch": batch, "triples": trip}) + "\n")
        log(f"kb batch {i // 150 + 1}/{(len(todo) + 149) // 150}: {len(trip)} triples")
        time.sleep(1)


def kb(exclude=frozenset(), name="kb"):
    ents = ents_by_subject()
    trip = [t for line in open(os.path.join(DATA, "kb_triples.jsonl"), encoding="utf8")
            for t in json.loads(line)["triples"] if t[1] not in exclude]
    qids = sorted({t[0] for t in trip})
    row = {q: i for i, q in enumerate(qids)}
    feat = {}
    r, c = [], []
    for s, p, o in trip:
        for f in (p + "=" + o, p):
            r.append(row[s])
            c.append(feat.setdefault(f, len(feat)))
    M = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(qids), len(feat)))
    M.data[:] = 1.0
    df = np.asarray(M.sum(0)).ravel()
    M = M[:, df >= 2]
    deg = np.asarray(M.sum(1)).ravel()
    keep = np.where(deg >= 3)[0]
    log(f"{name}: {len(trip)} triples, {len(keep)}/{len(qids)} items with >= 3 shared features, {M.shape[1]} features")
    X = ppmi_svd(M[keep])
    vec = {qids[i]: X[j] for j, i in enumerate(keep)}
    subs = [s for s, e in ents.items() if e["qid"] in vec]
    save(name, subs, np.stack([vec[ents[s]["qid"]] for s in subs]))


def glove():
    from huggingface_hub import snapshot_download
    from safetensors.numpy import load_file
    d = os.path.join(snapshot_download("sentence-transformers/average_word_embeddings_glove.6B.300d",
                                       revision="e5e8fec6971be8960cfaa853a77a6ddc62a265d7",
                                       local_files_only=True), "0_WordEmbeddings")
    vocab = json.load(open(os.path.join(d, "whitespacetokenizer_config.json"), encoding="utf8"))["vocab"]
    E = next(iter(load_file(os.path.join(d, "model.safetensors")).values()))
    idx = {w: i for i, w in enumerate(vocab)}
    subs, X = [], []
    for s in sorted({f["subject"] for f in load()}):
        toks = re.findall(r"[^\W_]+", s.lower())
        hit = [idx[t] for t in toks if t in idx]
        if toks and len(hit) * 2 >= len(toks):
            subs.append(s)
            X.append(E[hit].mean(0))
    X = np.stack(X).astype(np.float64)
    Xc = X - X.mean(0)
    V = np.linalg.svd(Xc, full_matrices=False)[2]
    X = X @ V.T  # PCA-ordered coordinates (a rotation: Procrustes at full rank is unaffected)
    log(f"glove: {len(subs)} subjects covered")
    save("glove", subs, X)


if __name__ == "__main__":
    for step in sys.argv[1:]:
        {"text": text, "graph": graph, "kb_fetch": kb_fetch, "kb": lambda: kb(),
         "kb_nobench": lambda: kb(BENCH_PROPS, "kb_nobench"), "glove": glove}[step]()
