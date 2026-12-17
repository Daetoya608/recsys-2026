"""Графики для experiments.ipynb."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FuncFormatter

BLUE, TEAL, GOLD, INK = '#3456A4', '#007D73', '#BF6329', '#182E48'


def axes(n, size):
    fig, ax = plt.subplots(1, n, figsize=size, layout='constrained')
    for a in ax:
        a.set_axisbelow(True)
        a.spines[['top', 'right', 'left']].set_visible(False)
        a.spines['bottom'].set_color('#CFD8E1')
        a.tick_params(colors=INK, labelsize=9, length=0, pad=6)
        a.grid(axis='y', color='#E6ECF1', linewidth=.8)
    return fig, ax


def heading(ax, title):
    ax.set_title(title, fontsize=11, fontweight='bold', loc='left', color=INK, pad=12)


def overview(train):
    fig, (a, b, c) = axes(3, (11.6, 3.35))
    hist = train.groupby('u', sort=False).size().to_numpy()
    pop = train.groupby('i', sort=False).size().to_numpy()
    freq = train.y.value_counts(normalize=True).sort_index().to_numpy()
    heading(a, 'Оценки в trainRatings')
    a.bar(['0', '1'], freq, color=[BLUE, TEAL], width=.58)
    a.set_ylim(0, 1.03)
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for x, y in enumerate(freq):
        a.text(x, y + .035, f'{y:.1%}', ha='center', fontsize=10, color=INK)
    a.set_xlabel('Оценка')
    heading(b, 'Длина истории')
    b.hist(hist, bins=np.geomspace(hist.min(), hist.max() + 1, 30),
           color=BLUE, edgecolor='white', linewidth=.5)
    b.set_xscale('log')
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    b.axvline(np.median(hist), color=GOLD, linewidth=2)
    b.text(.98, .94, f'Медиана {np.median(hist):.0f}', transform=b.transAxes,
           ha='right', va='top', fontsize=9, color=GOLD)
    b.set_xlabel('Оценок на читателя, лог. шкала')
    b.set_ylabel('Читатели')
    heading(c, 'Популярность статей')
    x = np.arange(1, len(pop)+1) / len(pop)
    y = np.cumsum(np.sort(pop)[::-1]) / pop.sum()
    c.plot(x, y, color=TEAL, lw=2)
    c.fill_between(x, x, y, color=TEAL, alpha=.08)
    c.plot([0, 1], [0, 1], color='#9AAEC0', ls='--', lw=1)
    c.scatter([.1], [y[len(pop)//10-1]], color=GOLD, zorder=4)
    c.text(.40, .12, f'На топ-10% приходится\n{y[len(pop)//10-1]:.1%} оценок',
           color=GOLD, fontsize=9)
    c.set(xlim=(0, 1), ylim=(0, 1.02), xlabel='Доля самых популярных статей',
          ylabel='Доля всех оценок')
    for axis in (c.xaxis, c.yaxis):
        axis.set_major_formatter(PercentFormatter(1, decimals=0))
    plt.show()


def filter_plot(lists):
    fig, (a, b) = axes(2, (10, 2.95))
    heading(a, 'Длина i2i-списка')
    for mask, label, color in [(lists.valid, 'До', BLUE), (lists.keep, 'После', TEAL)]:
        length = mask[lists.audit].sum(axis=1)
        a.hist(length, bins=np.arange(0, 77, 4), color=color, label=label,
               alpha=.84, edgecolor='white', linewidth=.6)
    a.legend(frameon=False)
    a.set(xlabel='Число кандидатов', ylabel='Число опор')
    heading(b, 'Согласие с автоматической разметкой')
    valid = lists.valid & lists.audit[:, None]
    scores, labels = lists.rel[valid], lists.labels[valid]
    bins = np.minimum((10*scores).astype(int), 9)
    count = np.bincount(bins, minlength=10)
    mean = np.bincount(bins, weights=labels, minlength=10) / np.maximum(count, 1)
    xs = np.arange(.05, 1., .1)
    b.bar(xs, mean, width=.085, color=TEAL)
    b.plot([0, 1], [0, 1], color=INK, ls='--', linewidth=1)
    b.axvline(lists.cutoff, color=GOLD, lw=1.5)
    b.text(lists.cutoff+.025, .92, f'Порог {lists.cutoff:.3f}', color=GOLD, fontsize=9)
    b.set(xlim=(0, 1), ylim=(0, 1.02), xlabel='Оценка модели', ylabel='Доля связанных пар')
    b.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    plt.show()


def compare(table):
    fig, axs = axes(2, (10.8, 3.2))
    names = ['Популярность', 'Без фильтра', 'Релевантность', 'Аттрактивность', 'Финальный бустинг']
    for j, ax in enumerate(axs):
        values = table.iloc[:, j].to_numpy()
        heading(ax, table.columns[j])
        y = np.arange(len(names))
        bars = ax.barh(y, values, height=.59, color=['#8A9EB5', '#788EC4', BLUE, '#42A496', TEAL])
        ax.set_yticks(y, names if j == 0 else [])
        ax.invert_yaxis()
        ax.set_xlim(0, max(values)*1.28)
        ax.grid(False)
        ax.set_xticks([])
        ax.spines['bottom'].set_visible(False)
        ax.bar_label(bars, labels=[f'{x:.4f}' for x in values], padding=5, fontsize=10, color=INK)
    plt.show()
