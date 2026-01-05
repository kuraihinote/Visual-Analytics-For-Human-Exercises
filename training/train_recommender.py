from __future__ import annotations

import argparse
from pathlib import Path
from collections import Counter

import joblib
from sklearn.feature_extraction import DictVectorizer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from training.dataset_builder import build_feature_dicts, load_dataset

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'recommender.joblib'
DEFAULT_REPORT_PATH = Path(__file__).resolve().parent / 'models' / 'recommender_report.txt'


def train_model(
    csv_path: Path | str | None,
    output_path: Path | str,
    report_path: Path | str,
    test_size: float,
    random_state: int,
    min_label_frequency: int = 5,
    calibrate: bool = False,
    calibration_method: str = 'sigmoid',
    min_reps: int = 1,
    min_rom: float = 0.0,
    max_posture_deviation: float | None = None,
    tag_low_quality: bool = False,
) -> None:
    df = load_dataset(csv_path)
    features, targets = build_feature_dicts(
        df,
        min_reps=min_reps,
        min_rom=min_rom,
        max_posture_deviation=max_posture_deviation,
        tag_low_quality=tag_low_quality,
    )

    label_counter = Counter()
    for target in targets:
        for label in target:
            label_counter[label] += 1

    # Drop rare labels to avoid noisy heads with no support.
    if min_label_frequency > 1:
        filtered_features = []
        filtered_targets = []
        for feat, targ in zip(features, targets):
            kept = [label for label in targ if label_counter[label] >= min_label_frequency]
            if kept:
                filtered_features.append(feat)
                filtered_targets.append(kept)
        features, targets = filtered_features, filtered_targets
        if not features:
            raise ValueError(f'All labels were below the min frequency of {min_label_frequency}.')

    vectorizer = DictVectorizer(sparse=True)
    X = vectorizer.fit_transform(features)

    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(targets)

    if Y.shape[1] == 0:
        raise ValueError('No target labels were found after processing the dataset.')

    label_summary = {label: label_counter.get(label, 0) for label in mlb.classes_}
    print('Label distribution (label: positive examples):')
    for label, count in sorted(label_summary.items(), key=lambda item: item[1], reverse=True):
        print(f'  {label}: {count}')

    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=test_size, random_state=random_state
    )

    base_lr = LogisticRegression(max_iter=1000, solver='lbfgs', class_weight='balanced')
    if calibrate:
        base_estimator = CalibratedClassifierCV(base_lr, method=calibration_method, cv=3)
    else:
        base_estimator = base_lr

    classifier = OneVsRestClassifier(base_estimator)
    classifier.fit(X_train, y_train)

    y_pred = classifier.predict(X_test)
    f1 = f1_score(y_test, y_pred, average='macro') if y_test.size else float('nan')
    report = classification_report(
        y_test, y_pred, target_names=mlb.classes_, zero_division=0
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            'vectorizer': vectorizer,
            'classifier': classifier,
            'label_binarizer': mlb,
        },
        output_path,
    )
    print(f'Saved learned recommender model to {output_path}')

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open('w', encoding='utf-8') as handle:
        handle.write(f'Macro F1: {f1:.4f}\n\n')
        handle.write(report)
        handle.write('\nLabel distribution (label: positive examples):\n')
        for label, count in sorted(label_summary.items(), key=lambda item: item[1], reverse=True):
            handle.write(f'  {label}: {count}\n')
    print(f'Wrote evaluation report to {report_path}')


def main() -> None:
    parser = argparse.ArgumentParser(description='Train a learned exercise recommender model.')
    parser.add_argument('--dataset', default=None, help='Path to exercise_dataset.csv (defaults to repository root).')
    parser.add_argument('--output', default=str(DEFAULT_MODEL_PATH), help='Where to store the trained model joblib file.')
    parser.add_argument('--report', default=str(DEFAULT_REPORT_PATH), help='Where to write the evaluation report.')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test split proportion (default: 0.2).')
    parser.add_argument('--random-state', type=int, default=42, help='Random seed for train/test split.')
    parser.add_argument('--min-label-frequency', type=int, default=5, help='Drop labels with fewer examples than this (default: 5).')
    parser.add_argument('--calibrate', action='store_true', help='Enable probability calibration (sigmoid, cv=3).')
    parser.add_argument('--calibration-method', choices=['sigmoid', 'isotonic'], default='sigmoid', help='Calibration method (default: sigmoid).')
    parser.add_argument('--min-reps', type=int, default=2, help='Filter out rows with fewer reps than this (default: 2).')
    parser.add_argument('--min-rom', type=float, default=10.0, help='Filter out rows with ROM below this (default: 10 deg).')
    parser.add_argument('--max-posture-deviation', type=float, default=60.0, help='Filter out rows with posture deviation above this (default: 60 deg).')
    parser.add_argument('--tag-low-quality', action='store_true', help='Instead of dropping low-quality rows, keep them and tag as low_quality.')
    args = parser.parse_args()

    train_model(
        csv_path=args.dataset,
        output_path=args.output,
        report_path=args.report,
        test_size=args.test_size,
        random_state=args.random_state,
        min_label_frequency=args.min_label_frequency,
        calibrate=args.calibrate,
        calibration_method=args.calibration_method,
        min_reps=args.min_reps,
        min_rom=args.min_rom,
        max_posture_deviation=args.max_posture_deviation,
        tag_low_quality=args.tag_low_quality,
    )


if __name__ == '__main__':
    main()
