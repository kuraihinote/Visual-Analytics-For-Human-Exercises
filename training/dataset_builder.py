from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import unicodedata

from src import recommendation_messages as recommendation_messages

DEFAULT_DATASET = Path(__file__).resolve().parents[1] / 'exercise_dataset.csv'


def _safe_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _split_field(value: object, delimiter: str) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item).strip().lower() for item in value if str(item).strip()]
    text = str(value).strip()
    if not text:
        return []
    return [item.strip().lower() for item in text.split(delimiter) if item.strip()]


def _parse_recommendations(value: object) -> List[str]:
    raw = str(value).strip() if value is not None else ''
    if not raw:
        return []
    raw = raw.replace('|', ';')
    suggestions: List[str] = []
    for chunk in raw.split(';'):
        item = chunk.strip()
        if not item:
            continue
        if '(' in item:
            item = item.split('(', 1)[0].strip()
        item = unicodedata.normalize('NFKC', item)
        item = (item
                .replace('\u2013', '-')
                .replace('\u2014', '-')
                .replace('\u2019', "'")
                .replace('\ufffd', '-'))
        canonical = recommendation_messages._canonicalise(item)
        if canonical and canonical.strip().lower() != 'nan':
            suggestions.append(canonical)
    return suggestions



def load_dataset(csv_path: Path | str | None = None) -> pd.DataFrame:
    path = Path(csv_path) if csv_path else DEFAULT_DATASET
    if not path.exists():
        raise FileNotFoundError(f'Exercise dataset not found at {path}')
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError('Exercise dataset is empty; record more sessions before training.')
    return df


def build_feature_dicts(
    df: pd.DataFrame,
    min_reps: int = 1,
    min_rom: float = 0.0,
    max_posture_deviation: Optional[float] = None,
    tag_low_quality: bool = False,
) -> Tuple[List[Dict[str, float]], List[List[str]]]:
    features: List[Dict[str, float]] = []
    targets: List[List[str]] = []

    for _, row in df.iterrows():
        recommendations = _parse_recommendations(row.get('recommended_next'))
        if not recommendations:
            continue

        total_reps = _safe_float(row.get('total_reps'))
        rom = _safe_float(row.get('range_of_motion'))
        posture = _safe_float(row.get('posture_deviation'))

        low_quality = False
        if total_reps < min_reps or rom < min_rom or (
            max_posture_deviation is not None and posture > max_posture_deviation
        ):
            if not tag_low_quality:
                continue
            low_quality = True

        feature: Dict[str, float] = {}
        feature['avg_speed'] = _safe_float(row.get('avg_speed'))
        feature['avg_acceleration'] = _safe_float(row.get('avg_acceleration'))
        feature['range_of_motion'] = _safe_float(row.get('range_of_motion'))
        feature['posture_deviation'] = _safe_float(row.get('posture_deviation'))
        feature['smoothness_score'] = _safe_float(row.get('smoothness_score'))
        feature['fatigue_level'] = _safe_float(row.get('fatigue_level'))

        if low_quality:
            feature['quality=low'] = 1.0

        body_part = str(row.get('body_part_focus') or 'unknown').strip().lower()
        feature[f'body_part={body_part}'] = 1.0

        dominant = str(row.get('dominant_muscle') or 'unknown').strip().lower()
        feature[f'dominant={dominant}'] = 1.0

        for goal in _split_field(row.get('goal_tags'), '|'):
            feature[f'goal={goal}'] = 1.0

        for issue in _split_field(row.get('issue_flags'), ';'):
            feature[f'issue={issue}'] = 1.0
        if low_quality:
            feature['issue=low_quality'] = 1.0

        features.append(feature)
        targets.append(recommendations)

    if not features:
        raise ValueError('No rows with recommendations were found; ensure the rule engine stores suggestions.')

    return features, targets


def export_dataset(features: Sequence[Dict[str, float]], targets: Sequence[Sequence[str]], output_path: Path | str) -> None:
    path = Path(output_path)
    records = []
    for feature, target in zip(features, targets):
        records.append({
            'features': json.dumps(feature, sort_keys=True),
            'targets': json.dumps(list(target), sort_keys=True),
        })
    df = pd.DataFrame(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
