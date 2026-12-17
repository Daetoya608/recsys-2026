"""Оценка на фиксированных пользователях. Идеальная выдача не зависит от кандидатов."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .ranking import DISCOUNT, IDEAL, columns, observations, personal_features, pool


METHODS = ['Популярность', 'i2i · до фильтра', 'i2i · релевантность',
           'i2i · аттрактивность', 'i2i · финальный бустинг']


def population(events, cat, part):
    n = cat.likes.shape[0]
    raw = events.loc[(events.part == part) & (events.y == 1), 'u']
    all_pos = np.bincount(raw, minlength=n)
    matrix = cat.observed[part]
    inside = np.asarray((matrix == 2).sum(axis=1)).ravel()
    anchor = np.diff(cat.likes.indptr) > 0
    active = anchor & (inside > 0)
    counts = [
        ('В подвыборке', n, all_pos.sum()),
        ('Нет положительных оценок', (all_pos == 0).sum(), 0),
        ('Вне каталога¹', ((all_pos > 0) & (inside == 0)).sum(),
         (all_pos - inside).sum()),
        ('Нет опоры при наличии цели', ((inside > 0) & ~anchor).sum(), inside[~anchor].sum()),
        ('Допущены к сравнению', active.sum(), inside[active].sum())]
    assert sum(x[1] for x in counts[1:]) == n
    assert sum(x[2] for x in counts[1:]) == all_pos.sum()
    return pd.DataFrame(counts, columns=['Правило', 'Пользователи', 'Цели']).set_index('Правило')


def eligible_targets(cat, u, part):
    ids, y = observations(cat.observed[part], u)
    return ids[y == 2]


def seen_mask(cat, u, part):
    mask = np.zeros(len(cat.pos), dtype=bool)
    for earlier in range(part):
        mask[columns(cat.observed[earlier], u)] = True
    return mask


def order_ids(ids, score, limit):
    return ids[np.lexsort((ids, -score))[:limit]]


def complete(ids, popular, k=10):
    if len(ids) >= k:
        return ids[:k]
    extra = popular[~np.isin(popular, ids)]
    return np.r_[ids, extra[:k-len(ids)]]


def user_scores(found, total):
    """Бинарная релевантность. total учитывает и пропущенные объекты."""
    return (found @ DISCOUNT) / IDEAL[min(total, 10)], found.sum(axis=-1)/total


@dataclass
class Evaluation:
    table: pd.DataFrame
    retrieval: pd.DataFrame
    per_user: np.ndarray
    users: np.ndarray
    recs: np.ndarray
    n_targets: np.ndarray
    n_candidates: np.ndarray


def evaluate(cat, lists, ranking, vectors, part=3, limit=100, batch=128):
    """Пакетная оценка top-10. Ранкеру не передаются метки текущего этапа."""
    if part not in (2, 3):
        raise ValueError('part должен быть равен 2 или 3')
    n, m = cat.likes.shape[0], len(cat.pos)
    available = (np.diff(cat.likes.indptr) > 0)
    active = np.asarray((cat.observed[part] == 2).sum(axis=1)).ravel() > 0
    users = np.flatnonzero(available & active)
    top = np.empty((len(users), len(METHODS), 10), dtype=np.int32)
    per_user = np.zeros((len(users), len(METHODS), 2))
    counts = np.zeros((len(users), 2), dtype=int)
    cand_recall = np.zeros((len(users), 2))
    n_targets = np.zeros(len(users), dtype=int)
    for start in range(0, len(users), batch):
        records, blocks = [], []
        for j in range(start, min(start + batch, len(users))):
            u = users[j]
            blocked = seen_mask(cat, u, part)
            base = cat.popular[~blocked[cat.popular]][:20]
            ids0, rel0 = pool(cat, lists, ranking.attr, u, blocked, filtered=False)
            ids, agg = pool(cat, lists, ranking.attr, u, blocked)
            counts[j] = len(ids0), len(ids)
            a = order_ids(ids0, rel0, limit)
            b = order_ids(ids, agg[:, 0], limit)
            c = order_ids(ids, agg[:, 1], 10)
            blocks.append(personal_features(cat, vectors, u, ids, agg))
            records.append((j, u, base, a, b, c, ids))
        features = np.vstack(blocks)
        pred = ranking.model.predict_proba(features)[:, 1] if len(features) else np.empty(0)
        offset = 0
        for j, u, base, a, b, c, ids in records:
            final = order_ids(ids, pred[offset:offset+len(ids)], 10)
            offset += len(ids)
            top[j] = [base[:10]] + [complete(x, base) for x in (a, b, c, final)]
            targets = eligible_targets(cat, u, part)
            n_targets[j] = len(targets)
            labels = np.zeros(m, dtype=bool)
            labels[targets] = True
            cand_recall[j] = [labels[x].sum() / len(targets) for x in (a, b)]
            hits = labels[top[j]]
            per_user[j, :, 0], per_user[j, :, 1] = user_scores(hits, len(targets))
        assert offset == len(pred)
    assert (np.diff(np.sort(top, axis=-1), axis=-1) > 0).all()
    assert (per_user >= 0).all() and (per_user <= 1.000001).all()
    assert (counts[:, 1] <= counts[:, 0]).all()
    table = pd.DataFrame(per_user.mean(axis=0), index=METHODS, columns=['NDCG@10', 'Recall@10'])
    table['Охват каталога'] = [np.unique(top[:, j]).size / m for j in range(len(METHODS))]
    retrieval = pd.DataFrame({'Среднее число кандидатов': counts.mean(axis=0),
                              'Меньше 10': (counts < 10).sum(axis=0),
                              f'Recall@{limit}': cand_recall.mean(axis=0)},
                             index=['До фильтра', 'После фильтра'])
    return Evaluation(table, retrieval, per_user, users, top, n_targets, counts)


def all_targets(events, cat, result):
    """Строгая проверка на всех тестовых лайках, даже за пределами каталога."""
    raw = events.loc[(events.part == 3) & (events.y == 1), 'u']
    total = np.bincount(raw, minlength=cat.likes.shape[0])
    users = result.users
    count = result.n_targets
    # У тех же читателей числители обеих метрик не меняются, увеличиваем знаменатели.
    dcg = result.per_user[:, :, 0] * IDEAL[np.minimum(count, 10), None]
    hits = result.per_user[:, :, 1] * count[:, None]
    ndcg = (dcg / IDEAL[np.minimum(total[users], 10), None]).sum(axis=0)
    recall = (hits / total[users, None]).sum(axis=0)
    # Без опор всем методам доступна только общая резервная выдача.
    # Если все цели вне каталога, числитель гарантированно нулевой.
    for u in np.flatnonzero((np.diff(cat.likes.indptr) == 0) & (total > 0)):
        top = cat.popular[~seen_mask(cat, u, 3)[cat.popular]][:10]
        a, b = user_scores(np.isin(top, eligible_targets(cat, u, 3)), total[u])
        ndcg += a
        recall += b
    return pd.DataFrame({'NDCG@10': ndcg, 'Recall@10': recall}, index=METHODS) / (total > 0).sum()


def differences(result, seed=2026, samples=1000):
    """Парный бутстреп по пользователям, фиксируем обученные модели."""
    rng = np.random.default_rng(seed)
    indices = [(2, 1), (3, 2), (4, 3), (4, 0)]
    delta = np.column_stack([result.per_user[:, i, 0] - result.per_user[:, j, 0]
                             for i, j in indices])
    means = np.empty((samples, len(indices)))
    for j in range(samples):
        means[j] = delta[rng.integers(0, len(delta), len(delta))].mean(axis=0)
    out = np.vstack([delta.mean(axis=0), np.quantile(means, [.025, .975], axis=0)]).T
    return pd.DataFrame(out, columns=['Δ NDCG@10', '2.5%', '97.5%'],
                        index=['Фильтр − исходные списки', 'Аттрактивность − релевантность',
                               'Бустинг − аттрактивность', 'Бустинг − популярность'])
