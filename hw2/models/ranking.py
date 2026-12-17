"""Бустинг для пар и финальный бустинг для кандидатов пользователя."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

DISCOUNT = 1 / np.log2(np.arange(2, 12))
IDEAL = np.r_[0., DISCOUNT.cumsum()]


def columns(mat, u):
    return mat.indices[mat.indptr[u]:mat.indptr[u+1]]


def observations(mat, u):
    a, b = mat.indptr[u:u+2]
    return mat.indices[a:b], mat.data[a:b]


def pair_examples(cat, lists, users, part):
    """Неразмеченные кандидаты не становятся отрицательными примерами."""
    width = lists.ids.shape[1]
    rows = []
    observed = cat.observed[part]
    lookup = np.zeros(len(cat.meta), dtype=np.int8)
    for u in users:
        history = columns(cat.likes, u)
        idx, y = observations(observed, u)
        lookup[idx] = y
        values = lookup[lists.ids[history]]
        a, b = np.nonzero(lists.keep[history] & (values > 0))
        lookup[idx] = 0
        if len(a):
            # Порядок групп и кандидатов внутри каждой группы фиксирован.
            flat = history[a] * width + b
            rows.append(np.column_stack([np.full(len(a), u), flat, values[a, b] - 1]))
    ex = np.concatenate(rows).astype(np.int32)
    return ex[:, 0], ex[:, 1], ex[:, 2]


def group_quality(user, pair, y, lists, attr):
    width = lists.ids.shape[1]
    anchor, dst = pair // width, lists.ids.ravel()[pair]
    boundary = np.r_[True, (np.diff(user) != 0) | (np.diff(anchor) != 0)]
    group = np.cumsum(boundary) - 1
    size = np.bincount(group)
    pos = np.bincount(group, weights=y).astype(int)
    labels = {'Все с лайком': pos > 0, 'Есть и 0, и 1': (pos > 0) & (size > pos)}
    result = pd.DataFrame(index=labels.keys())
    result['Групп'] = [int(mask.sum()) for mask in labels.values()]
    result['Пар'] = [int(size[mask].sum()) for mask in labels.values()]
    for name, score in [('Релевантность', lists.rel), ('Аттрактивность', attr)]:
        order = np.lexsort((dst, -score.ravel()[pair], group))
        rank = np.arange(len(y)) - np.repeat(np.flatnonzero(boundary), size)
        mask = rank < 10
        dcg = np.bincount(group[mask], weights=y[order[mask]] * DISCOUNT[rank[mask]])
        result[name] = [(dcg[use] / IDEAL[np.minimum(pos[use], 10)]).mean()
                        for use in labels.values()]
    return result


def booster(seed, iterations, leaves):
    return HistGradientBoostingClassifier(max_iter=iterations, max_leaf_nodes=leaves,
                                          learning_rate=.08, l2_regularization=3,
                                          min_samples_leaf=60, early_stopping=False,
                                          random_state=seed)


@dataclass
class Ranking:
    attr: np.ndarray
    metrics: pd.DataFrame
    sizes: pd.DataFrame
    model: HistGradientBoostingClassifier


def pool(cat, lists, attr, u, blocked, filtered=True):
    """Одна строка на уникального кандидата. Слияние по всем лайкам пользователя."""
    history = columns(cat.likes, u)
    use = lists.keep if filtered else lists.valid
    row, slot = np.nonzero(use[history])
    anchor = history[row]
    candidate = lists.ids[anchor, slot]
    select = ~blocked[candidate]
    candidate, anchor, slot = candidate[select], anchor[select], slot[select]
    ids, inv = np.unique(candidate, return_inverse=True)
    r = lists.rel[anchor, slot]
    rel_sum = np.bincount(inv, weights=r, minlength=len(ids))
    if not filtered:
        return ids, rel_sum
    a = attr[anchor, slot]
    cnt = np.bincount(inv, minlength=len(ids))
    att_sum = np.bincount(inv, weights=a, minlength=len(ids))
    peak_r = np.zeros(len(ids), dtype='f')
    peak_a = np.zeros(len(ids), dtype='f')
    np.maximum.at(peak_r, inv, r)
    np.maximum.at(peak_a, inv, a)
    return ids, np.column_stack([rel_sum, att_sum, cnt, peak_r, peak_a,
                                 rel_sum / cnt, att_sum / cnt]).astype('f')


def personal_features(cat, vectors, u, ids, aggregates):
    user_vec, item_vec = vectors
    pop, neg = cat.pos[ids], cat.neg[ids]
    graph = np.einsum('ij,j->i', item_vec[ids], user_vec[u])
    history_size = len(columns(cat.likes, u))
    return np.column_stack([aggregates, graph, np.log1p(pop), np.log1p(neg),
                            (pop + 4) / (pop + neg + 30),
                            np.full(len(ids), history_size)]).astype('f')


def train_ranking(cat, lists, vectors, seed):
    # Разные читатели дают метки для двух последовательных бустингов.
    n = cat.likes.shape[0]
    a, b = np.split(np.random.default_rng(seed + 9).permutation(n), [int(.60*n)])
    _, pair, y = pair_examples(cat, lists, a, 1)
    x = lists.features.reshape(-1, lists.features.shape[-1])
    clf = booster(seed, 90, 15).fit(x[pair], y)
    attr = np.zeros_like(lists.rel)
    attr[lists.keep] = clf.predict_proba(lists.features[lists.keep])[:, 1]
    sizes = [['Обучение пар', len(y), int(y.sum()), y.mean()]]
    vu, vp, vy = pair_examples(cat, lists, range(n), 2)
    sizes.append(['Проверка пар', len(vy), int(vy.sum()), vy.mean()])
    validation = group_quality(vu, vp, vy, lists, attr)

    x_user, y_user = [], []
    labels = np.zeros(len(cat.meta), dtype=np.int8)
    for u in b:
        idx, val = observations(cat.observed[1], u)
        labels[idx] = val
        ids, agg = pool(cat, lists, attr, u, labels == 0)
        if len(ids):
            x_user.append(personal_features(cat, vectors, u, ids, agg))
            y_user.append(labels[ids] - 1)
        labels[idx] = 0
    features, target = np.vstack(x_user), np.concatenate(y_user)
    sizes.append(['Обучение выдачи', len(target), int(target.sum()), target.mean()])
    model = booster(seed + 1, 100, 15).fit(features, target)
    summary = pd.DataFrame(sizes, columns=['Выборка', 'Примеров', 'Лайков', 'Доля 1'])
    return Ranking(attr, validation, summary.set_index('Выборка'), model)
