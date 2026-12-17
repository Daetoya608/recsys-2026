"""Каталог задаётся историей и доступностью текста, без статистики из будущих частей."""
import csv
import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


@dataclass
class Catalog:
    meta: pd.DataFrame
    likes: sparse.csr_matrix
    dislikes: sparse.csr_matrix
    observed: list
    popular: np.ndarray
    pos: np.ndarray
    neg: np.ndarray


def load_texts(root, candidates):
    csv.field_size_limit(2**26)
    wanted = set(candidates)
    rows = {}
    with gzip.open(Path(root) / 'item_meta.gz', "rt", encoding="utf-8", newline="") as f:
        for line in csv.DictReader(f):
            key = int(line["itemId"])
            if key not in wanted:
                continue
            title = " ".join(line["title"].split())
            body = " ".join(line["content"][:5000].split())
            if title and len(body) >= 240:
                # Два непересекающихся фрагмента. Конец текста видит только разметчик.
                cut = min(700, len(body) // 2)
                rows[key] = (title, body[:cut], body[cut:cut+1800])
    return rows


def catalog(events, ids, root, max_items=12000, min_likes=8):
    n = int(events.u.max()) + 1
    liked = events.loc[(events.part == 0) & (events.y == 1), 'i']
    counts = np.bincount(liked, minlength=len(ids))
    eligible = np.flatnonzero(counts >= min_likes)
    ordered = eligible[np.argsort(-counts[eligible], kind='stable')]
    texts = load_texts(root, ids[ordered])
    indices = np.array([i for i in ordered if ids[i] in texts][:max_items])
    meta = pd.DataFrame([texts[ids[i]] for i in indices], columns=['title', 'lead', 'tail_text'])
    meta['itemId'] = ids[indices]
    mapping = np.full(len(ids), -1, dtype=np.int32)
    mapping[indices] = np.arange(len(indices))
    local = mapping[events.i.to_numpy()]

    def select(part, y=None):
        use = (events.part.to_numpy() == part) & (local >= 0)
        if y is not None:
            use &= (events.y.to_numpy() == y)
        rows, cols = events.u.to_numpy()[use], local[use]
        vals = np.ones(len(cols), dtype=np.float32) if y is not None else events.y.to_numpy()[use] + 1
        csr = sparse.csr_matrix((vals, (rows, cols)), shape=(n, len(indices)))
        assert csr.nnz == len(cols), "Повтор оценки"
        return csr

    likes, dislikes = select(0, 1), select(0, 0)
    # В observed храним 0 для отсутствующей оценки, 1 для дизлайка, 2 для лайка.
    observed = [select(j) for j in range(4)]
    pos = likes.getnnz(axis=0)
    neg = dislikes.getnnz(axis=0)
    return Catalog(meta, likes, dislikes, observed, np.argsort(-pos, kind='stable'), pos, neg)
