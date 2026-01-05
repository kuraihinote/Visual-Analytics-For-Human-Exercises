from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.recommendation import RecommendationEngine
from src.recommendation_ml import LearnedRecommendationEngine


class _HybridRecommender:
    def __init__(self, learned: LearnedRecommendationEngine, db_path: Path | str, confidence_threshold: float = 0.35) -> None:
        self.learned = learned
        self.rule = RecommendationEngine(db_path)
        self.confidence_threshold = confidence_threshold

    @staticmethod
    def _deduplicate(items):
        unique = []
        seen = set()
        for item in items or []:
            key = str(item.get('exercise', '')).strip().lower()
            if key in seen:
                continue
            seen.add(key)
            unique.append(item)
        return unique

    def _filter_confident(self, suggestions, top_n):
        deduped = self._deduplicate(suggestions)
        if not deduped:
            return [], False
        confident = []
        for item in deduped:
            confidence = item.get('confidence')
            if confidence is None or confidence >= self.confidence_threshold:
                confident.append(item)
        if confident:
            return confident[: top_n or len(confident)], True
        return deduped[: top_n or len(deduped)], False

    def suggest(self, goal: Optional[str], session_profile, top_n: int = 3):
        suggestions = self.learned.suggest(goal=goal, session_profile=session_profile, top_n=top_n)
        selected, used_confident = self._filter_confident(suggestions, top_n)
        if selected:
            if top_n:
                existing = {item['exercise'].strip().lower() for item in selected}
                fallback = self.rule.suggest(goal=goal, session_profile=session_profile, top_n=top_n)
                for item in fallback:
                    key = item['exercise'].strip().lower()
                    if key in existing:
                        continue
                    selected.append(item)
                    existing.add(key)
                    if len(selected) >= top_n:
                        break
            return selected[: top_n or len(selected)]
        if suggestions and not used_confident:
            print('Learned recommender confidence too low; falling back to rule-based logic.')
        return self.rule.suggest(goal=goal, session_profile=session_profile, top_n=top_n)

    def suggest_from_history(self, goal: Optional[str], min_history: int = 5, top_n: int = 3):
        return self.rule.suggest_from_history(goal=goal, min_history=min_history, top_n=top_n)


def get_recommender(mode: str, db_path: Path | str, model_path: Optional[Path | str] = None):
    normalized = (mode or 'rule').lower()
    if normalized == 'learned':
        learned_engine = LearnedRecommendationEngine(model_path=model_path)
        if not learned_engine.is_ready:
            print('Learned recommender not ready; falling back to rule-based suggestions.')
            return RecommendationEngine(db_path)
        return _HybridRecommender(learned_engine, db_path)
    return RecommendationEngine(db_path)


__all__ = ['get_recommender']
