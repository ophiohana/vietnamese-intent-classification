"""Analyze frozen test predictions without retraining or exporting raw text."""
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]


def analyze(root=ROOT):
    root = Path(root)
    df = pd.read_csv(root / 'artifacts/evaluation_details/predictions.csv')
    output = root / 'results/evaluation'
    slices, pairs, changes, disagreement = [], [], [], []
    for (name, version), group in df.groupby(['model', 'train_version']):
        masks = {'all': group['correct'].notna(), 'seen': ~group['unseen'], 'unseen': group['unseen'],
                 'overlap': group['overlap_original_train'], 'non_overlap': ~group['overlap_original_train']}
        for slice_name, mask in masks.items():
            s = group.loc[mask]
            slices.append({'model': name, 'train_version': version, 'subset': slice_name,
                'samples': len(s), 'correct': int(s['correct'].sum()),
                'accuracy': accuracy_score(s.y_true, s.y_pred) if len(s) else None,
                'observed_macro_f1': f1_score(s.y_true, s.y_pred, labels=sorted(set(s.y_true)), average='macro', zero_division=0) if len(s) else None})
        counts = group.loc[~group.correct].groupby(['y_true', 'y_pred']).size().reset_index(name='count')
        for row in counts.to_dict('records'):
            pairs.append({'model': name, 'train_version': version, **row})
    for name, group in df.groupby('model'):
        p = group.pivot(index='sample_id', columns='train_version', values='correct')
        a, b = p['original'], p['clean']
        changes.append({'model': name, 'both_correct': int((a & b).sum()),
                        'both_wrong': int((~a & ~b).sum()), 'improved': int((~a & b).sum()),
                        'worsened': int((a & ~b).sum())})
    for version, group in df[df.model != 'Majority'].groupby('train_version'):
        p = group.pivot(index='sample_id', columns='model', values='y_pred')
        c = group.pivot(index='sample_id', columns='model', values='correct')
        disagreement.append({'train_version': version, 'samples': len(p),
            'all_agree': int((p.nunique(axis=1) == 1).sum()),
            'disagree': int((p.nunique(axis=1) > 1).sum()),
            'all_correct': int(c.all(axis=1).sum()), 'all_wrong': int((~c).all(axis=1).sum())})
    for name, rows in [('subset_metrics', slices), ('confusion_pairs', pairs), ('cleaning_transitions', changes), ('model_disagreement', disagreement)]:
        result = pd.DataFrame(rows)
        if name == 'confusion_pairs':
            result = result.reindex(columns=['model', 'train_version', 'y_true', 'y_pred', 'count']).sort_values(['model', 'train_version', 'count'], ascending=[True, True, False])
        result.to_csv(output / f'{name}.csv', index=False)
    print(pd.DataFrame(changes).to_string(index=False))
    print('Aggregated error analysis saved to:', output)


if __name__ == '__main__':
    analyze()
