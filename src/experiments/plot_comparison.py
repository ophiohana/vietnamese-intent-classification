"""Plot test comparisons and per-model confusion matrices."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def plot(root=ROOT):
    root = Path(root)
    results = root / 'results/evaluation'
    figures = root / 'results/figures'
    figures.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(results / 'test_summary.csv')
    for metric in ['accuracy', 'macro_f1', 'observed_macro_f1', 'weighted_f1']:
        p = df.pivot(index='model', columns='train_version', values=metric).reindex(['Majority', 'NB', 'SVM', 'ANN'])
        ax = p[['original', 'clean']].plot.bar(figsize=(9, 5), rot=0)
        ax.set_title(f'Test {metric.replace("_", " ")} by model')
        ax.set_ylabel('Score'); ax.set_ylim(0, 1.12)
        for bars in ax.containers:
            ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9)
        ax.legend(title='Training data'); ax.grid(axis='y', alpha=.25)
        fig = ax.get_figure(); fig.tight_layout()
        fig.savefig(figures / f'eval_{metric}.png', dpi=200); plt.close(fig)
    for model in ('svm', 'nb', 'ann'):
        for version in ('original', 'clean'):
            p = pd.read_csv(results / model / version / 'confusion_matrix.csv', index_col=0)
            # Display all labels in the CSV, but omit zero-support rows/columns in the plot only.
            keep = (p.sum(axis=0).to_numpy() + p.sum(axis=1).to_numpy()) > 0
            p = p.loc[keep, keep]
            fig, ax = plt.subplots(figsize=(12, 10))
            values = p.to_numpy()
            image = ax.imshow(values, cmap='Blues', aspect='auto')
            ax.set_xticks(np.arange(len(p.columns)), p.columns, rotation=90, fontsize=8)
            ax.set_yticks(np.arange(len(p.index)), p.index, fontsize=8)
            for i, j in zip(*np.nonzero(values)):
                ax.text(j, i, str(values[i,j]), ha='center', va='center', fontsize=7,
                        color='white' if values[i,j] > values.max()/2 else 'black')
            ax.set(xlabel='Predicted intent', ylabel='True intent', title=f'Test confusion matrix: {model.upper()} / {version}')
            fig.colorbar(image, ax=ax); fig.tight_layout()
            fig.savefig(figures / f'eval_cm_{model}_{version}.png', dpi=200); plt.close(fig)
    print('Evaluation figures saved to:', figures)


if __name__ == '__main__':
    plot()
