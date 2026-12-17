"""Потоковое чтение архива Дзена и воспроизводимое разбиение внутри пользователя."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import tarfile
from array import array
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
FILES = ("user_ratings.gz", "item_meta.gz")


def unpack(root: Path):
    """Извлекаем только два обычных файла под собственными именами."""
    root = Path(root)
    if all((root / name).is_file() for name in FILES):
        return
    archive = root / "zen_dataset.tar.gz"
    if not archive.exists():
        raise FileNotFoundError(f"Поместите архив в {archive} (см. DATA.md)")
    import shutil
    with tarfile.open(archive, "r|gz") as tar:
        for entry in tar:
            name = Path(entry.name).name
            if name not in FILES or not entry.isfile():
                continue
            dest = root / name
            temp = dest.with_suffix(".part")
            with tar.extractfile(entry) as source, temp.open("wb") as target:
                shutil.copyfileobj(source, target, length=2**20)
            temp.replace(dest)
    for name in FILES:
        if not (root / name).is_file():
            raise ValueError(f"Нет {name} в архиве")


def ratings(raw):
    # В CSV словари с одинарными кавычками. Ключи — десятичные ID.
    if not raw or raw == "nan":
        return {}
    return json.loads(raw.replace("'", '"'))


def prepare(root, seed=SEED, modulus=6):
    """Собираем статистику всего набора. В памяти оставляем только подвыборку."""
    root = Path(root)
    unpack(root)
    cache = root / f"sample-v1-{seed}-{modulus}.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as arrays:
            return {key: arrays[key] for key in arrays}

    csv.field_size_limit(2**26)
    item_ids, user_ids = set(), set()
    events = np.zeros((2, 2), dtype=np.int64)
    uid, item, value, split = array("q"), array("q"), array("b"), array("b")
    borders = [0]
    with gzip.open(root / FILES[0], "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            user = int(row["userId"])
            if user in user_ids:
                raise ValueError("Повтор userId")
            user_ids.add(user)
            train = ratings(row["trainRatings"])
            test = ratings(row["testRatings"])
            for j, part in enumerate((train, test)):
                item_ids.update(part)
                n_pos = sum(part.values())
                events[j] += (len(part) - n_pos, n_pos)

            key = hashlib.blake2b(f"{seed}:{user}".encode(), digest_size=8).digest()
            if int.from_bytes(key, "little") % modulus or len(train) < 50 or sum(train.values()) < 8:
                continue
            uid.append(user)
            for j, part in enumerate((train, test)):
                item.extend(map(int, part.keys()))
                value.extend(part.values())
                split.extend([j] * len(part))
            borders.append(len(item))
    y = np.asarray(value, dtype=np.int8)
    assert np.isin(y, [0, 1]).all()
    result = dict(users=np.asarray(uid, dtype=np.int64), items=np.asarray(item, dtype=np.int64),
                  offsets=np.asarray(borders), y=y, test=np.asarray(split, dtype=bool),
                  n_all_users=np.array(len(user_ids)), n_all_items=np.array(len(item_ids)),
                  events=events)
    np.savez(cache, **result)
    return result


def split_events(raw, seed=SEED):
    """0 — история, 1 — обучение, 2 — валидация, 3 — исходный тест."""
    n = len(raw["users"])
    user = np.repeat(np.arange(n, dtype=np.int32), np.diff(raw["offsets"]))
    part = np.full(len(user), 3, dtype=np.int8)
    rng = np.random.default_rng(seed)
    for lo, hi in zip(raw["offsets"][:-1], raw["offsets"][1:]):
        order = rng.permutation(np.flatnonzero(~raw["test"][lo:hi])) + lo
        a, b = int(.6 * len(order)), int(.8 * len(order))
        part[order[:a]], part[order[a:b]], part[order[b:]] = 0, 1, 2
    ids, item = np.unique(raw["items"], return_inverse=True)
    return pd.DataFrame(dict(u=user, i=item.astype(np.int32), y=raw["y"], part=part)), ids
