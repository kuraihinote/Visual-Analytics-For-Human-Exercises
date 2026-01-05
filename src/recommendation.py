from __future__ import annotations

import hashlib
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from src.recommendation_messages import render_suggestion

BODY_PART_ALIASES: Dict[str, str] = {
    "chest": "chest",
    "upper_body": "upper_body",
    "push": "upper_body",
    "triceps": "triceps",
    "shoulders": "shoulders",
    "shoulder": "shoulders",
    "back": "back",
    "pull": "back",
    "legs": "legs",
    "lower_body": "legs",
    "quads": "legs",
    "glutes": "legs",
    "hamstrings": "legs",
    "core": "core",
    "abs": "core",
}
DEFAULT_BODY_PART = "upper_body"

EXERCISE_LIBRARY: Dict[str, List[str]] = {
    "upper_body": [
        "Standard push-up",
        "Incline push-up",
        "Diamond push-up",
        "Decline push-up",
    ],
    "chest": [
        "Wide-grip push-up",
        "Tempo push-up",
        "Chest squeeze push-up",
    ],
    "triceps": [
        "Diamond push-up",
        "Bench dip",
        "Close-grip push-up",
    ],
    "shoulders": [
        "Pike push-up",
        "Hand-release push-up",
        "Plank shoulder tap",
    ],
    "back": [
        "Inverted row",
        "Band pull-apart",
        "Superman hold",
    ],
    "core": [
        "Forearm plank",
        "Hollow hold",
        "Dead bug",
    ],
    "legs": [
        "Bodyweight squat",
        "Reverse lunge",
        "Glute bridge",
    ],
}

SUPPORT_LIBRARY: Dict[str, List[str]] = {
    "mobility": [
        "World's greatest stretch",
        "Thoracic spine opener",
        "Scapular wall slide",
    ],
    "posture": [
        "Incline push-up with slow eccentric",
        "Band external rotation",
    ],
    "recovery": [
        "Child's pose breathing",
        "Cat-cow flow",
    ],
    "speed": [
        "Explosive clap push-up",
        "Medicine ball chest pass",
    ],
}


class RecommendationEngine:
    """Rule-based recommendation engine using recent performance and goals."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    def suggest(
        self,
        goal: Optional[str],
        session_profile: Optional[Dict[str, object]] = None,
        top_n: int = 3,
    ) -> List[Dict[str, str]]:
        normalized_goal = self._normalize_body_part(goal)
        profile = session_profile or self._aggregate_recent_metrics(limit=5)
        if not profile:
            return []
        return self._build_recommendations(normalized_goal, profile, top_n)

    def suggest_from_history(
        self,
        goal: Optional[str] = None,
        min_history: int = 5,
        top_n: int = 3,
    ) -> List[Dict[str, str]]:
        normalized_goal = self._normalize_body_part(goal)
        profile = self._aggregate_recent_metrics(limit=min_history)
        if not profile or profile.get("sample_count", 0) < min_history:
            return []
        return self._build_recommendations(normalized_goal, profile, top_n)

    @staticmethod
    def _normalize_body_part(goal: Optional[str]) -> str:
        if not goal:
            return DEFAULT_BODY_PART
        normalized = BODY_PART_ALIASES.get(goal.lower())
        return normalized or goal.lower()

    @staticmethod
    def _mean(values: List[float]) -> float:
        cleaned = [value for value in values if value is not None]
        if not cleaned:
            return 0.0
        return sum(cleaned) / len(cleaned)

    def _aggregate_recent_metrics(self, limit: int) -> Optional[Dict[str, object]]:
        if not self.db_path.exists():
            return None

        try:
            with sqlite3.connect(self.db_path) as connection:
                connection.row_factory = sqlite3.Row
                cursor = connection.cursor()
                cursor.execute(
                    """
                    SELECT
                        body_part_focus,
                        range_of_motion,
                        posture_deviation,
                        fatigue_level,
                        smoothness_score,
                        avg_speed,
                        avg_acceleration,
                        dominant_muscle,
                        issue_flags,
                        recommended_next
                    FROM ExerciseProgress
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                )
                rows = cursor.fetchall()
        except sqlite3.Error:
            return None

        if not rows:
            return None

        body_parts: Counter[str] = Counter()
        dominant_muscles: Counter[str] = Counter()
        rom_values: List[float] = []
        posture_values: List[float] = []
        fatigue_values: List[float] = []
        smoothness_values: List[float] = []
        speed_values: List[float] = []
        accel_values: List[float] = []
        issues: List[str] = []
        recent_recommendations: List[str] = []

        for row in rows:
            body_part = row["body_part_focus"]
            if body_part:
                body_parts[body_part] += 1
            dominant = row["dominant_muscle"]
            if dominant:
                dominant_muscles[dominant] += 1

            for bucket, target in (
                (rom_values, "range_of_motion"),
                (posture_values, "posture_deviation"),
                (fatigue_values, "fatigue_level"),
                (smoothness_values, "smoothness_score"),
                (speed_values, "avg_speed"),
                (accel_values, "avg_acceleration"),
            ):
                value = row[target]
                if value is not None:
                    bucket.append(float(value))

            issue_flags = row["issue_flags"]
            if issue_flags:
                for flag in str(issue_flags).split(';'):
                    clean_flag = flag.strip()
                    if clean_flag:
                        issues.append(clean_flag)

            recent_field = row["recommended_next"] if 'recommended_next' in row.keys() else None
            if recent_field:
                for entry in str(recent_field).split(';'):
                    name = entry.strip()
                    if not name:
                        continue
                    if '(' in name:
                        name = name.split('(')[0].strip()
                    if name:
                        recent_recommendations.append(name)

        profile: Dict[str, object] = {
            "sample_count": len(rows),
            "range_of_motion": self._mean(rom_values),
            "posture_deviation": self._mean(posture_values),
            "fatigue_level": self._mean(fatigue_values),
            "smoothness_score": self._mean(smoothness_values),
            "avg_speed": self._mean(speed_values),
            "avg_acceleration": self._mean(accel_values),
            "issues": issues,
            "body_part_focus": body_parts.most_common(1)[0][0] if body_parts else DEFAULT_BODY_PART,
            "dominant_muscle": dominant_muscles.most_common(1)[0][0] if dominant_muscles else "unknown",
            "recent_recommendations": recent_recommendations,
        }
        return profile

    def _recent_recommendation_names(self, limit: int = 6) -> List[str]:
        if not self.db_path.exists():
            return []
        try:
            with sqlite3.connect(self.db_path) as connection:
                cursor = connection.cursor()
                cursor.execute(
                    "SELECT recommended_next FROM ExerciseProgress ORDER BY id DESC LIMIT ?",
                    (limit,),
                )
                rows = cursor.fetchall()
        except sqlite3.Error:
            return []

        names: List[str] = []
        seen = set()
        for (payload,) in rows:
            if not payload:
                continue
            for entry in str(payload).split(';'):
                name = entry.strip()
                if not name:
                    continue
                if '(' in name:
                    name = name.split('(')[0].strip()
                lowered = name.lower()
                if lowered and lowered not in seen:
                    names.append(name)
                    seen.add(lowered)
        return names

    def _build_recommendations(
        self,
        goal: str,
        profile: Dict[str, object],
        top_n: int,
    ) -> List[Dict[str, str]]:
        target_goal = goal or profile.get("body_part_focus", DEFAULT_BODY_PART)
        exercises = EXERCISE_LIBRARY.get(target_goal, EXERCISE_LIBRARY.get(DEFAULT_BODY_PART, []))

        recent_recommendations = profile.get("recent_recommendations") or self._recent_recommendation_names(limit=max(top_n or 3, 6))
        recent_set = {name.strip().lower() for name in recent_recommendations if name}

        suggestions: List[Dict[str, str]] = []
        added: set[str] = set()

        range_of_motion = float(profile.get("range_of_motion", 0.0) or 0.0)
        posture_deviation = float(profile.get("posture_deviation", 0.0) or 0.0)
        fatigue_level = float(profile.get("fatigue_level", 0.0) or 0.0)
        smoothness = float(profile.get("smoothness_score", 0.0) or 0.0)
        avg_speed = float(profile.get("avg_speed", 0.0) or 0.0)
        dominant_muscle = str(profile.get("dominant_muscle", "unknown") or "unknown")

        raw_goal_tags = profile.get("goal_tags", []) or []
        if isinstance(raw_goal_tags, str):
            goal_tags = {tag.strip().lower() for tag in raw_goal_tags.split('|') if tag.strip()}
        else:
            goal_tags = {str(tag).strip().lower() for tag in raw_goal_tags if str(tag).strip()}

        rom_threshold = 12.0
        posture_threshold = 12.0
        fatigue_threshold = 0.45
        speed_threshold = 0.35
        smoothness_threshold = 0.02

        if 'strength' in goal_tags:
            speed_threshold = 0.45
            fatigue_threshold = 0.4
        if 'endurance' in goal_tags:
            fatigue_threshold = 0.35
            speed_threshold = 0.30
        if 'mobility' in goal_tags:
            rom_threshold = 15.0
            posture_threshold = 10.0
        if 'stability' in goal_tags or 'form' in goal_tags:
            smoothness_threshold = 0.015
            posture_threshold = min(posture_threshold, 10.0)

        def stable_pick(options: List[str], salt: str) -> Optional[str]:
            if not options:
                return None
            seed = f"{salt}|{profile.get('sample_count', 0)}|{avg_speed:.3f}|{smoothness:.3f}|{fatigue_level:.3f}"
            digest = int(hashlib.sha1(seed.encode('utf-8')).hexdigest(), 16)
            return options[digest % len(options)]

        def rotate(options: List[str], salt: str) -> List[str]:
            if not options:
                return []
            seed = f"{salt}|{profile.get('sample_count', 0)}|{avg_speed:.3f}|{range_of_motion:.3f}"
            digest = int(hashlib.sha1(seed.encode('utf-8')).hexdigest(), 16)
            shift = digest % len(options)
            return options[shift:] + options[:shift]

        def add(exercise: str, reason: str, priority: int, *, avoid_recent: bool = True) -> None:
            normalized = exercise.strip()
            key = normalized.lower()
            if key in added:
                return
            recently_used = key in recent_set
            if avoid_recent and recently_used:
                return
            contextual_reason = (reason or '').strip()
            if recently_used:
                if contextual_reason:
                    contextual_reason = f"{contextual_reason} This appears again because recent sessions flagged the same limiter."
                else:
                    contextual_reason = "Repeat this drill to finish addressing the limiter highlighted in recent sessions."
            friendly = render_suggestion(normalized, base_reason=contextual_reason or None)
            friendly["priority"] = priority + (1 if recently_used else 0)
            suggestions.append(friendly)
            added.add(key)

        mobility_move = None
        if range_of_motion and range_of_motion < rom_threshold:
            mobility_move = stable_pick(SUPPORT_LIBRARY.get('mobility', []), 'mobility')
            if mobility_move:
                reason = (
                    f"Average range of motion registered {range_of_motion:.1f} deg (target {rom_threshold:.1f} deg)."
                    f" {mobility_move} primes the shoulders and spine before your next set."
                )
                add(mobility_move, reason, 0, avoid_recent=False)

        if posture_deviation and posture_deviation > posture_threshold:
            posture_move = stable_pick(SUPPORT_LIBRARY.get('posture', []), 'posture') or mobility_move
            if posture_move:
                reason = (
                    f"Posture deviation averaged {posture_deviation:.1f} deg; {posture_move} reinforces stacked alignment"
                    " so your hips and ribs travel together."
                )
                add(posture_move, reason, 1, avoid_recent=False)

        if fatigue_level and fatigue_level > fatigue_threshold:
            recovery_move = stable_pick(SUPPORT_LIBRARY.get('recovery', []), 'recovery')
            if recovery_move:
                reason = (
                    f"Fatigue index hit {fatigue_level:.2f}; add {recovery_move} as an active recovery reset before your next push."
                )
                add(recovery_move, reason, 2, avoid_recent=False)

        if avg_speed and avg_speed < speed_threshold:
            speed_move = stable_pick(SUPPORT_LIBRARY.get('speed', []), 'speed')
            if speed_move:
                reason = (
                    f"Average rep speed was {avg_speed:.2f} reps/s. {speed_move} injects power so you re-accelerate out of the bottom."
                )
                add(speed_move, reason, 2, avoid_recent=False)

        if smoothness and smoothness > smoothness_threshold:
            tempo_move = stable_pick(SUPPORT_LIBRARY.get('mobility', []), 'smoothness')
            if tempo_move and tempo_move != mobility_move:
                reason = (
                    f"Tempo variance measured {smoothness:.3f}; flow through {tempo_move} to groove a steadier rhythm."
                )
                add(tempo_move, reason, 3)

        if dominant_muscle != 'unknown' and dominant_muscle != target_goal:
            complementary_options = EXERCISE_LIBRARY.get(dominant_muscle, [])
            complementary_move = stable_pick(complementary_options, f'complementary:{dominant_muscle}')
            if complementary_move:
                reason = (
                    f"Recent sets favored your {dominant_muscle}; {complementary_move} balances the chain while you target {target_goal.replace('_', ' ')}."
                )
                add(complementary_move, reason, 3)

        rotated_exercises = rotate(exercises, f'base:{target_goal}')

        def base_reason_for(name: str) -> str:
            focus_bits: List[str] = []
            if smoothness > smoothness_threshold:
                focus_bits.append('tempo control')
            if range_of_motion < rom_threshold:
                focus_bits.append('full depth')
            if posture_deviation > posture_threshold:
                focus_bits.append('stacked alignment')
            if fatigue_level > fatigue_threshold:
                focus_bits.append('sustainable volume')
            if not focus_bits and goal_tags:
                tag = next(iter(goal_tags))
                focus_bits.append(f'{tag} gains')
            if not focus_bits:
                focus_bits.append('continued progress')
            focus_text = ' and '.join(focus_bits)
            return f"Layer {name} next to reinforce {focus_text} while staying in the push-up pattern."

        for exercise in rotated_exercises:
            add(exercise, base_reason_for(exercise), 4)

        if not suggestions and exercises:
            for exercise in rotate(exercises, 'fallback'):
                add(exercise, f"Rotate in {exercise} to keep your {target_goal.replace('_', ' ')} work varied.", 4, avoid_recent=False)
                if top_n and len(suggestions) >= top_n:
                    break
        ordered = sorted(suggestions, key=lambda item: item["priority"])
        trimmed = ordered[: top_n or len(ordered)]
        return [{"exercise": item["exercise"], "reason": item["reason"]} for item in trimmed]




