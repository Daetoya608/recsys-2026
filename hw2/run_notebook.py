"""Запуск в новом ядре с заменой ноутбука только при успехе."""
import os
from pathlib import Path
import sys
import asyncio

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent


def run():
    if sys.platform == 'win32' and sys.version_info < (3, 14):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '4'
    os.environ['PYTHONHASHSEED'] = '2026'
    os.environ['PYTHONPATH'] = str(ROOT)
    source = ROOT / 'experiments.ipynb'
    nb = nbformat.read(source, as_version=4)
    client = NotebookClient(nb, kernel_name='python3', timeout=1200,
                            resources={'metadata': {'path': str(ROOT)}}, record_timing=False)
    client.execute()
    nbformat.validate(nb)
    assert all(c.execution_count is not None for c in nb.cells if c.cell_type == 'code')
    temp = source.with_suffix('.ipynb.part')
    nbformat.write(nb, temp)
    temp.replace(source)
    print(f'OK: {source.name} ({sys.version.split()[0]})')


if __name__ == '__main__':
    run()
