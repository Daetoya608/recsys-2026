"""Двухслойный LightGCN на положительных рёбрах. Градиенты BPR без автодифференцирования."""
import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.preprocessing import normalize


def row_sample(matrix, users, rng):
    start = matrix.indptr[users]
    length = matrix.indptr[users + 1] - start
    return matrix.indices[start + (rng.random(len(users)) * length).astype(np.int32)]


def lightgcn(likes, dislikes, seed, dim=32, steps=40, batch=65536, lr=.045):
    """E = (I + S + S²) E0 / 3, S — симметрично нормированная матрица графа."""
    n, m = likes.shape
    rng = np.random.default_rng(seed)
    du = np.maximum(1, likes.getnnz(axis=1)).astype('f')
    di = np.maximum(1, likes.getnnz(axis=0)).astype('f')
    r = likes.multiply(du[:, None] ** -.5).multiply(di[None, :] ** -.5).tocsr()
    s = sparse.bmat([[None, r], [r.T, None]], format="csr", dtype=np.float32)

    def propagate(z):
        z1 = s @ z
        return (z + z1 + s @ z1) / 3

    eligible = np.flatnonzero((np.diff(likes.indptr) > 0) & (np.diff(dislikes.indptr) > 0))
    z = .10 * rng.standard_normal((n + m, dim), dtype=np.float32)
    first, second = np.zeros_like(z), np.zeros_like(z)
    curve = []
    columns = np.arange(3 * batch)
    ones = np.ones(3 * batch, dtype='f')
    for step in range(1, steps + 1):
        # Тройка содержит только явные ответы 1 и 0 одного читателя из истории.
        u = rng.choice(eligible, batch)
        p = n + row_sample(likes, u, rng)
        q = n + row_sample(dislikes, u, rng)
        embedding = propagate(z)
        diff = embedding[p] - embedding[q]
        margin = np.einsum("ij,ij->i", embedding[u], diff)
        curve.append(float(np.logaddexp(0, -margin).mean()))
        scale = -expit(-margin[:, None])
        gp = scale * embedding[u]
        add = sparse.csr_matrix((ones, (np.r_[u, p, q], columns)), shape=(n + m, 3 * batch))
        grad_e = add @ np.vstack((scale * diff, gp, -gp))
        # Оператор переноса симметричен, поэтому его транспонированная версия та же.
        grad = propagate(grad_e) / batch + 1e-6 * z
        first = .9 * first + .1 * grad
        second = .999 * second + .001 * grad**2
        z -= lr * (first / (1 - .9**step)) / (np.sqrt(second / (1 - .999**step)) + 1e-8)
    emb = propagate(z)
    return normalize(emb[:n]), normalize(emb[n:]), np.asarray(curve)
