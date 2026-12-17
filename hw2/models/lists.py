"""Построение i2i-пар и проверка обобщения фильтра на новых опорных статьях."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, f1_score, fbeta_score, roc_auc_score
from sklearn.preprocessing import normalize


@dataclass
class Lists:
    ids: np.ndarray
    valid: np.ndarray
    rel: np.ndarray
    keep: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    audit: np.ndarray
    cutoff: float
    report: pd.DataFrame
    scores: dict


def encode(text, seed):
    vector = TfidfVectorizer(token_pattern=r'(?u)\b[а-яёa-z]{4,}\b', min_df=3, max_df=.22,
                             max_features=42000, sublinear_tf=True, dtype=np.float32)
    bow = vector.fit_transform(text)
    latent = TruncatedSVD(n_components=80, n_iter=5, random_state=seed).fit_transform(bow)
    return bow, normalize(latent)


def similarities(matrix, src, dst, batch=8192):
    out = np.empty(len(src), dtype='f')
    for k in range(0, len(out), batch):
        a, b = src[k:k+batch], dst[k:k+batch]
        left, right = matrix[a], matrix[b]
        if isinstance(matrix, np.ndarray):
            vals = np.einsum('ij,ij->i', left, right)
        else:
            vals = left.multiply(right).sum(axis=1).A1
        out[k:k+batch] = vals
    return out


def top_neighbors(scores, offset, k):
    # При равных оценках выбираем меньший индекс, в том числе на границе top-k.
    scores[np.arange(len(scores)), offset + np.arange(len(scores))] = -np.inf
    top = np.argpartition(scores, -k, axis=1)[:, -k:]
    for row, selected in zip(scores, top):
        boundary = row[selected].min()
        equal = np.flatnonzero(row == boundary)
        selected[row[selected] == boundary] = equal[:np.sum(row[selected] == boundary)]
    return top


def retrieve(cat, graph, text, sizes=(32, 24, 16), block=200):
    """Объединяем совместные лайки, LightGCN и близость начал статей."""
    m = len(cat.pos)
    ids = np.full((m, sum(sizes)), -1, dtype=np.int32)
    count = np.zeros_like(ids, dtype='f')
    r = cat.likes
    norm = np.sqrt(cat.pos.astype('f') + 10.)
    for start in range(0, m, block):
        stop = min(start + block, m)
        sl = slice(start, stop)
        common = (r[:, sl].T @ r).toarray()
        collab = common / norm[sl, None] / norm[None, :]
        a = top_neighbors(collab, start, sizes[0])
        b = top_neighbors(graph[sl] @ graph.T, start, sizes[1])
        c = top_neighbors(text[sl] @ text.T, start, sizes[2])
        for row in range(stop - start):
            candidates = np.unique(np.r_[a[row][common[row, a[row]] > 0], b[row], c[row]])
            ids[start+row, :len(candidates)] = candidates
            count[start+row, :len(candidates)] = common[row, candidates]
    return ids, count


def build_lists(cat, item_vec, seed, sizes=(32, 24, 16)):
    meta, m = cat.meta, len(cat.meta)
    front, z = encode(meta.title + ' ' + meta.title + ' ' + meta.lead, seed)
    ids, count = retrieve(cat, item_vec, z, sizes)
    valid = ids >= 0
    src = np.where(valid)[0]
    dst = ids[valid]
    assert not np.any(src == dst)
    assert ((np.diff(ids, axis=1) > 0) | ~valid[:, 1:]).all()
    title = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 4), min_df=3,
                            max_features=40000, dtype=np.float32).fit_transform(meta.title)
    joint = count[valid]
    cos = joint / np.sqrt((cat.pos[src] + 10.) * (cat.pos[dst] + 10.))
    graph_sim = similarities(item_vec, src, dst)
    x_rel = np.column_stack([similarities(title, src, dst), similarities(front, src, dst),
                             similarities(z, src, dst), graph_sim, cos,
                             np.log1p(joint)]).astype('f')
    del title, front, z
    # Независимая слабая разметка из непересекающейся части исходного текста.
    tail_bow, tail_z = encode(meta.tail_text, seed + 1)
    lex = similarities(tail_bow, src, dst)
    sem = similarities(tail_z, src, dst)
    y = (lex >= .12) | ((lex >= .035) & (sem >= .55))
    del tail_bow, tail_z

    # Разбиение по опорам. Обратное направление той же пары из обучения убираем.
    fold = np.random.default_rng(seed).permutation(m) % 10
    train = (fold[src] < 7) & (fold[dst] < 7)
    # Между dev и аудитом тоже не должно быть обратных пар.
    dev = (fold[src] == 7) & (fold[dst] < 8)
    audit = fold[src] >= 8
    model = HistGradientBoostingClassifier(max_iter=75, max_leaf_nodes=15, learning_rate=.10,
                                            l2_regularization=2., early_stopping=False,
                                            random_state=seed)
    model.fit(x_rel[train], y[train])
    pred = model.predict_proba(x_rel)[:, 1].astype('f')
    grid = np.arange(.05, .81, .025)
    # Потерянного кандидата ранкер восстановить не сможет, поэтому ценим полноту.
    quality = [fbeta_score(y[dev], pred[dev] >= t, beta=2) for t in grid]
    cutoff = float(grid[np.argmax(quality)])
    stats = dict(train=int(train.sum()), dev=int(dev.sum()), audit=int(audit.sum()),
                 f2_dev=max(quality),
                 roc_auc=roc_auc_score(y[audit], pred[audit]),
                 pr_auc=average_precision_score(y[audit], pred[audit]),
                 f1=f1_score(y[audit], pred[audit] >= cutoff))
    labels = np.zeros_like(valid)
    labels[valid] = y
    rel = np.zeros_like(count)
    rel[valid] = pred
    keep = valid & (rel >= cutoff)
    rows = []
    for name, use in [('До фильтра', valid), ('После фильтра', keep)]:
        mask = use[fold >= 8]
        positive = labels[fold >= 8] & mask
        rows.append([name, len(mask), mask.sum(), mask.sum(axis=1).mean(),
                     positive.sum()/mask.sum(), (mask.sum(axis=1) == 0).sum()])
    report = pd.DataFrame(rows, columns=['Списки', 'Опор', 'Пар', 'Средняя длина',
                                         'Доля связанных', 'Пустых']).set_index('Списки')

    # Доступны только статистики истории, в том числе сглаженная частота лайка.
    shown = cat.pos + cat.neg
    rate = (cat.pos + 30 * cat.pos.sum() / shown.sum()) / (shown + 30)
    x_attr = np.column_stack([x_rel, pred, np.log1p(cat.pos[dst]), np.log1p(shown[dst]),
                              rate[dst], rate[src], joint / cat.pos[src],
                              joint / cat.pos[dst], np.log1p(cat.pos[src])])
    features = np.zeros((*ids.shape, x_attr.shape[1]), dtype='f')
    features[valid] = x_attr
    return Lists(ids, valid, rel, keep, features, labels, fold >= 8, cutoff, report, stats)
