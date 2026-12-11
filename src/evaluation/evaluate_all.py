"""Evaluate frozen classifiers on the official PhoATIS test split."""
import argparse
from pathlib import Path
from hashlib import sha256

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report

from src.data_loader import load_all_splits
from src.preprocess import prepare_splits
from src.evaluation.metrics import (
    get_evaluation_labels, calculate_metrics,
    generate_classification_report, generate_confusion_matrix,
)
from src.models.ann.model import IntentANN

ROOT = Path(__file__).resolve().parents[2]
VERSIONS = ('original', 'clean')
MODELS = ('SVM', 'NB', 'ANN')


def load_predictor(root, name, version, train_labels):
    """Load the exact tuned model, its own vectorizer and metadata."""
    root = Path(root)
    if name == 'ANN':
        directory = root / 'artifacts' / 'ann' / 'tuned' / version
        paths = [directory / f for f in ('model.pt', 'vectorizer.joblib', 'label_encoder.joblib')]
        checkpoint = torch.load(paths[0], map_location='cpu', weights_only=True)
        vectorizer = joblib.load(paths[1])
        encoder = joblib.load(paths[2])
        classes = encoder.classes_.tolist()
        if classes != checkpoint['classes'] or len(classes) != checkpoint['num_classes']:
            raise ValueError('ANN label encoder does not match checkpoint.')
        model = IntentANN(input_dim=checkpoint['input_dim'],
                          num_classes=checkpoint['num_classes'],
                          hidden_dims=checkpoint['hidden_dims'], dropout=checkpoint['dropout'])
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        input_dim = checkpoint['input_dim']
        metadata = checkpoint

        def predict(X):
            ids = []
            with torch.inference_mode():
                for start in range(0, X.shape[0], 128):
                    batch = torch.from_numpy(X[start:start+128].toarray()).float()
                    ids.extend(model(batch).argmax(dim=1).numpy().tolist())
            return encoder.inverse_transform(np.asarray(ids, dtype=int))
    else:
        folder, prefix = ('svm', 'svm') if name == 'SVM' else ('naive_bayes', 'nb')
        paths = [root / 'artifacts' / folder / f'{prefix}_{version}.joblib']
        metadata = joblib.load(paths[0])
        model = metadata['model']
        vectorizer = metadata['vectorizer']
        classes = model.classes_.tolist()
        input_dim = model.n_features_in_
        if 'classes' in metadata and metadata['classes'] != classes:
            raise ValueError(f'{name}: inconsistent artifact classes.')
        if 'input_dim' in metadata and metadata['input_dim'] != input_dim:
            raise ValueError(f'{name}: inconsistent artifact dimension.')
        predict = model.predict
    if metadata['train_version'] != version:
        raise ValueError(f'{name}: artifact train version mismatch.')
    if set(classes) != set(train_labels):
        raise ValueError(f'{name}: artifact classes do not match current train labels.')
    if len(vectorizer.vocabulary_) != input_dim:
        raise ValueError(f'{name}: vectorizer dimension mismatch.')
    info = {k: metadata[k] for k in ('experiment', 'C', 'class_weight', 'alpha', 'seed', 'random_state', 'dev_macro_f1') if k in metadata}
    info['num_features'] = input_dim
    info['artifact_sha256'] = ';'.join(sha256(p.read_bytes()).hexdigest() for p in paths)
    return vectorizer, predict, info


def evaluate(root=ROOT, data_dir=None):
    root = Path(root)
    raw = load_all_splits(data_dir=data_dir)
    prepared = {v: prepare_splits(raw, train_version=v) for v in VERSIONS}
    test = prepared['original']['test'].reset_index(drop=True)
    texts = test['normalized_sentence'].tolist()
    y_true = test['intent'].to_numpy(dtype=str)
    train_labels = {v: prepared[v]['train']['intent'].to_numpy(dtype=str) for v in VERSIONS}
    all_train = set().union(*(set(y) for y in train_labels.values()))
    labels = get_evaluation_labels(all_train, y_true)
    overlap = test['normalized_sentence'].isin(prepared['original']['train']['normalized_sentence']).to_numpy()
    rows, detail_frames, reports = [], [], {}

    # Load and verify all artifacts on dev before scoring any test predictions.
    loaded = {}
    for version in VERSIONS:
        dev = prepared[version]['dev']
        other_test = prepared[version]['test'].reset_index(drop=True)
        if not test[['normalized_sentence', 'intent']].equals(other_test[['normalized_sentence', 'intent']]):
            raise ValueError('Test splits differ between training versions.')
        y_dev = dev['intent'].to_numpy(dtype=str)
        dev_labels = get_evaluation_labels(train_labels[version], y_dev)
        for name in MODELS:
            vectorizer, predict, info = load_predictor(root, name, version, train_labels[version])
            actual = calculate_metrics(y_dev, predict(vectorizer.transform(dev['normalized_sentence'])), dev_labels)['macro_f1']
            expected = info.get('dev_macro_f1')
            if expected is None or not np.isclose(actual, expected, atol=1e-8, rtol=0):
                raise ValueError(f'{name}/{version}: dev Macro-F1 mismatch: {actual} vs {expected}. Check artifacts and data.')
            loaded[name, version] = vectorizer, predict, info
            print(f'Verified {name}/{version}: dev Macro-F1={actual:.6f}')

    def record(name, version, y_pred, zero_mask, info):
        y_pred = np.asarray(y_pred, dtype=str)
        if y_pred.shape != y_true.shape or not set(y_pred).issubset(set(train_labels[version])):
            raise ValueError(f'{name}/{version}: invalid predictions.')
        metrics = calculate_metrics(y_true, y_pred, labels)
        unseen = ~np.isin(y_true, train_labels[version])
        rows.append({'model': name, 'train_version': version, 'split': 'test',
                     'test_samples': len(y_true), 'evaluation_labels': len(labels),
                     'observed_labels': len(set(y_true)), 'unseen_samples': int(unseen.sum()),
                     'zero_vector_rows': int(zero_mask.sum()) if zero_mask is not None else None,
                     **metrics, **info})
        key = (name, version)
        reports[key] = (generate_classification_report(y_true, y_pred, labels),
                        generate_confusion_matrix(y_true, y_pred, labels),
                        classification_report(y_true, y_pred, labels=labels, zero_division=0, output_dict=True))
        detail_frames.append(pd.DataFrame({'sample_id': np.arange(len(test)), 'model': name,
            'train_version': version, 'sentence': test['sentence'], 'y_true': y_true, 'y_pred': y_pred,
            'correct': y_true == y_pred, 'unseen': unseen, 'overlap_original_train': overlap,
            'zero_vector': zero_mask if zero_mask is not None else False}))

    for version in VERSIONS:
        for name in MODELS:
            vectorizer, predict, info = loaded[name, version]
            X = vectorizer.transform(texts).tocsr()
            # Do not use interactive inference: it rejects zero vectors.
            record(name, version, predict(X), X.getnnz(axis=1) == 0, info)
        majority = pd.Series(train_labels[version]).value_counts().idxmax()
        record('Majority', version, np.repeat(majority, len(y_true)), None, {'majority_label': majority})

    public = root / 'results' / 'evaluation'
    private = root / 'artifacts' / 'evaluation_details'
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(public / 'test_summary.csv', index=False)
    for (name, version), (report, matrix, per_class) in reports.items():
        directory = public / name.lower() / version
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'classification_report.txt').write_text(report, encoding='utf-8')
        pd.DataFrame(matrix, index=labels, columns=labels).to_csv(directory / 'confusion_matrix.csv')
        pd.DataFrame([{'intent': l, **per_class[l]} for l in labels]).to_csv(directory / 'per_class.csv', index=False)
    pd.concat(detail_frames, ignore_index=True).to_csv(private / 'predictions.csv', index=False)
    print(summary[['model', 'train_version', 'accuracy', 'macro_f1', 'observed_macro_f1', 'weighted_f1']].to_string(index=False))
    print('Aggregated results:', public)
    print('Private sample-level results (do not commit):', private)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=None)
    args = parser.parse_args()
    evaluate(data_dir=args.data_dir)


if __name__ == '__main__':
    main()
