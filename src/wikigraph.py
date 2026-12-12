"""Offline Wikipedia entity linking and hyperlink-graph donor from SQL dumps (enwiki 20261201).

link:  subject string -> ns0 page (exact title, one redirect hop) -> QID via page_props; disambiguation pages dropped.
graph: pagelinks rows touching the linked pages (article namespace only):
       out-links (entity page -> link target id) and in-links (linking page id -> entity).
No answer (object) information is used anywhere.
"""
import json
import os
import re
import sys
import time
import zlib

import ahocorasick
import numpy as np

from facts import DATA, load

DUMPS = os.path.join(DATA, "dumps")
P = lambda t: os.path.join(DUMPS, f"enwiki-20261201-{t}.sql.gz")  # noqa: E731
OUT = os.path.join(DATA, "wiki")


def log(m):
    print(time.strftime("%H:%M:%S ") + m, flush=True)


def blocks(path, size=32 << 20):
    """Decompressed text blocks of the data section, cut on newlines."""
    d, carry, started = zlib.decompressobj(31), b"", False
    with open(path, "rb") as f:
        while True:
            raw = f.read(size)
            if not raw:
                break
            data = d.decompress(raw)
            while d.eof and d.unused_data:
                rest = d.unused_data
                d = zlib.decompressobj(31)
                data += d.decompress(rest)
            data = carry + data
            cut = data.rfind(b"\n") + 1
            data, carry = data[:cut], data[cut:]
            if not started:
                i = data.find(b"INSERT INTO")
                if i < 0:
                    continue
                data, started = data[i:], True
            j = data.find(b"/*!40000 ALTER TABLE")
            if j >= 0:
                yield data[:j]
                return
            yield data


def sql_escape(title):
    return title.replace("\\", "\\\\").replace("'", "\\'").replace('"', '\\"')


def sql_unescape(s):
    return re.sub(r"\\(.)", lambda m: {"n": "\n", "0": "\0", "r": "\r"}.get(m.group(1), m.group(1)), s)


def to_title(s):
    s = s.strip().replace(" ", "_")
    return s[:1].upper() + s[1:]


def find_titles(table, titles, tail_re):
    """Rows `(id,0,'title'<tail>` of `table` for titles in the set -> {title: (id, tail groups)}."""
    A = ahocorasick.Automaton()
    for t in titles:
        A.add_word(",0,'" + sql_escape(t).encode("utf8").decode("latin-1") + "'", t)
    A.make_automaton()
    out = {}
    tail = re.compile(tail_re)
    for blk in blocks(P(table)):
        s = blk.decode("latin-1")
        for end, t in A.iter(s):
            k = s.rfind("(", 0, end)
            pid = s[k + 1:s.index(",", k)]
            if not pid.isdigit():
                continue
            m = tail.match(s, end + 1)
            if m:
                out[t] = (int(pid),) + m.groups()
    return out


def link():
    subjects = sorted({f["subject"] for f in load()})
    t_of = {s: to_title(s) for s in subjects}
    log(f"page pass 1: {len(subjects)} subjects")
    pages = find_titles("page", set(t_of.values()), r",(\d),")  # title -> (page_id, is_redirect)
    redir_ids = {v[0]: t for t, v in pages.items() if v[1] == "1"}
    log(f"found {len(pages)} titles, {len(redir_ids)} redirects; redirect pass")
    rd = {}
    rx = re.compile(rb"^\((\d+),0,'((?:[^'\\]|\\.)*)'", re.M)
    for blk in blocks(P("redirect")):
        for m in rx.finditer(blk):
            pid = int(m.group(1))
            if pid in redir_ids:
                rd[redir_ids[pid]] = sql_unescape(m.group(2).decode("utf8"))
    log(f"resolved {len(rd)} redirects; page pass 2")
    targets = find_titles("page", set(rd.values()), r",(\d),")
    final = {}  # subject -> (canonical title, page_id)
    for s, t in t_of.items():
        if t in pages and pages[t][1] == "0":
            final[s] = (t, pages[t][0])
        elif t in rd and rd[t] in targets and targets[rd[t]][1] == "0":
            final[s] = (rd[t], targets[rd[t]][0])
    ids = {pid for _, pid in final.values()}
    log(f"{len(final)} subjects on article pages; page_props pass")
    qid, dis = {}, set()
    rx = re.compile(rb"^\((\d+),'(wikibase_item|disambiguation)','([^']*)'", re.M)
    for blk in blocks(P("page_props")):
        for m in rx.finditer(blk):
            pid = int(m.group(1))
            if pid in ids:
                if m.group(2) == b"wikibase_item":
                    qid[pid] = m.group(3).decode()
                else:
                    dis.add(pid)
    ents = {s: {"title": t, "page_id": pid, "qid": qid[pid],
                "redirect_title": t_of[s] if t_of[s] != t else None}
            for s, (t, pid) in final.items() if pid not in dis and pid in qid}
    json.dump(ents, open(os.path.join(DATA, "entities.json"), "w", encoding="utf8"), ensure_ascii=False)
    log(f"linked {len(ents)}/{len(subjects)} subjects ({len(dis & ids)} disambiguation pages dropped), "
        f"{len({e['qid'] for e in ents.values()})} distinct QIDs")


def graph():
    ents = json.load(open(os.path.join(DATA, "entities.json"), encoding="utf8"))
    pids = np.array(sorted({e["page_id"] for e in ents.values()}), dtype=np.int64)
    titles = {e["title"] for e in ents.values()} | {e["redirect_title"] for e in ents.values() if e["redirect_title"]}
    canon = {e["title"]: e["page_id"] for e in ents.values()}
    canon.update({e["redirect_title"]: e["page_id"] for e in ents.values() if e["redirect_title"]})
    log(f"linktarget pass for {len(titles)} titles")
    lt = find_titles("linktarget", titles, r"\)")
    lt_ids = np.array(sorted(v[0] for v in lt.values()), dtype=np.int64)
    lt_to_page = {v[0]: canon[t] for t, v in lt.items()}
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, "lt_map.npy"), np.array(list(lt_to_page.items()), dtype=np.int64))
    log(f"{len(lt_ids)} link targets; pagelinks pass")
    import io
    import pandas as pd
    outs, ins, n_rows, t0 = [], [], 0, time.time()
    for k, blk in enumerate(blocks(P("pagelinks"))):
        d = blk.replace(b"INSERT INTO `pagelinks` VALUES\n", b"").translate(None, b"();")
        a = pd.read_csv(io.BytesIO(d), header=None, usecols=[0, 1, 2], dtype=np.int64, engine="c").values
        a = a[a[:, 1] == 0]
        n_rows += len(a)
        o = a[np.isin(a[:, 0], pids)]
        outs.append(o[:, [0, 2]])
        i = a[np.isin(a[:, 2], lt_ids)]
        ins.append(i[:, [2, 0]])
        if k % 50 == 0:
            log(f"block {k}: {n_rows / 1e6:.0f}M ns0 rows, {sum(map(len, outs))} out, {sum(map(len, ins))} in, "
                f"{time.time() - t0:.0f}s")
    outs, ins = np.concatenate(outs), np.concatenate(ins)
    ins[:, 0] = np.vectorize(lt_to_page.get)(ins[:, 0]) if len(ins) else ins[:, 0]
    np.save(os.path.join(OUT, "out_edges.npy"), outs)  # (entity page_id, target lt_id)
    np.save(os.path.join(OUT, "in_edges.npy"), ins)  # (entity page_id, source page_id)
    log(f"done: {n_rows} ns0 rows; {len(outs)} out-edges, {len(ins)} in-edges")


if __name__ == "__main__":
    {"link": link, "graph": graph}[sys.argv[1]]()
