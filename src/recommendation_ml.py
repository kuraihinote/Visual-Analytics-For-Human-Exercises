from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set

import joblib
import numpy as np

from training.dataset_builder import _split_field
from src.recommendation_messages import render_suggestion

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / 'training' / 'models' / 'recommender.joblib'


class LearnedRecommendationEngine:
    """Wrapper around a scikit-learn multi-label classifier trained offline."""

    def __init__(self, model_path: Optional[Path | str] = None) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self._vectorizer = None
        self._classifier = None
        self._label_binarizer = None
        self.is_ready = False
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            return
        payload = joblib.load(self.model_path)
        self._vectorizer = payload.get('vectorizer')
        self._classifier = payload.get('classifier')
        self._label_binarizer = payload.get('label_binarizer')
        if self._vectorizer is not None and self._classifier is not None and self._label_binarizer is not None:
            self.is_ready = True

    @staticmethod
    def _build_feature_dict(goal: Optional[str], session_profile: Dict[str, object]) -> Dict[str, float]:
        feature: Dict[str, float] = {}
        feature['avg_speed'] = float(session_profile.get('avg_speed') or 0.0)
        feature['avg_acceleration'] = float(session_profile.get('avg_acceleration') or 0.0)
        feature['range_of_motion'] = float(session_profile.get('range_of_motion') or 0.0)
        feature['posture_deviation'] = float(session_profile.get('posture_deviation') or 0.0)
        feature['smoothness_score'] = float(session_profile.get('smoothness_score') or 0.0)
        feature['fatigue_level'] = float(session_profile.get('fatigue_level') or 0.0)

        body_part = (goal or session_profile.get('body_part') or 'unknown').strip().lower()
        feature[f'body_part={body_part}'] = 1.0

        dominant = str(session_profile.get('dominant_muscle') or 'unknown').strip().lower()
        feature[f'dominant={dominant}'] = 1.0

        for tag in _split_field(session_profile.get('goal_tags'), '|'):
            feature[f'goal={tag}'] = 1.0

        raw_issues = session_profile.get('issues', [])
        if isinstance(raw_issues, str):
            issues_iterable = _split_field(raw_issues, ';')
        elif raw_issues is None:
            issues_iterable = []
        else:
            issues_iterable = [str(issue).strip().lower() for issue in raw_issues if str(issue).strip()]
        for issue_text in issues_iterable:
            feature[f'issue={issue_text}'] = 1.0

        return feature

    def suggest(self, goal: Optional[str], session_profile: Dict[str, object], top_n: int = 3) -> List[Dict[str, str]]:
        if not self.is_ready:
            return []

        feature = self._build_feature_dict(goal, session_profile)
        vector = self._vectorizer.transform([feature])

        try:
            probabilities = self._classifier.predict_proba(vector)[0]
        except AttributeError:
            raw = self._classifier.decision_function(vector)
            probabilities = np.atleast_1d(raw)[0]

        probabilities = np.asarray(probabilities)
        indices = np.argsort(probabilities)[::-1]

        results: List[Dict[str, str]] = []
        classes = self._label_binarizer.classes_
        for idx in indices:
            if idx >= len(classes):
                continue
            score = float(probabilities[idx])
            if score <= 0 and results:
                continue
            exercise = classes[idx]
            results.append({'exercise': exercise, 'confidence': score})
            if top_n and len(results) >= top_n:
                break

        friendly = [render_suggestion(item['exercise'], confidence=item.get('confidence')) for item in results]

        deduped: List[dict] = []
        seen: Set[str] = set()
        for suggestion in friendly:
            key = suggestion.get('exercise', '').strip().lower()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(suggestion)
        return deduped


__all__ = [
    'LearnedRecommendationEngine',
    'DEFAULT_MODEL_PATH',
]
