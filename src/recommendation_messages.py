from __future__ import annotations

from typing import Dict

CANONICAL_MESSAGES: Dict[str, str] = {
    "World's greatest stretch": "Open with two controlled reps per side of the World's Greatest Stretch to loosen hips and thoracic spine.",
    "Incline push-up with slow eccentric": "Use a bench or step for incline push-ups and lower for a slow three-count to keep shoulders, hips, and heels aligned.",
    "Explosive clap push-up": "Add 4-6 explosive clap push-ups to build pressing power.",
    "Tempo push-up": "Run a tempo push-up set (3-second lower, 1-second pause) to smooth out your rhythm.",
    "Thoracic spine opener": "Perform 8-10 thoracic spine rotations per side on all fours to unlock mid-back mobility.",
    "Child's pose breathing": "Take a 45-second child's pose with deep belly breaths to reset before the next set.",
    "Chest squeeze push-up": "Finish with chest-squeeze push-ups, pressing inward on handles or dumbbells to fire the pecs.",
    "Wide-grip push-up": "Follow with a set of wide-grip push-ups to load the chest more heavily.",
    "Band external rotation": "Band external rotation reinforces stacked shoulder alignment so your hips and ribs travel together.",
    "Scapular wall slide": "Scapular wall slides reset your scap mechanics and open the chest before your next set.",
    "Diamond push-up": "Layer diamond push-ups to emphasise triceps drive while keeping elbows tucked.",
    "Medicine ball chest pass": "Use a medicine ball chest pass to add power and re-accelerate out of the bottom.",
    "Standard push-up": "Return to standard push-ups to consolidate tempo control and even loading.",
    "Cat-cow flow": "Flow through cat-cow to mobilise your spine between push-up sets.",
    "Include a short power drill to build explosiveness before returning to standard push-ups.": "Include a short power drill to build explosiveness before returning to standard push-ups.",
    "Work in an active recovery interval-walk it off, shake out the arms, and reset your breathing before the next set.": "Work in an active recovery interval—walk it off, shake out the arms, and reset your breathing before the next set.",
}

_MESSAGE_TO_EXERCISE: Dict[str, str] = {message: exercise for exercise, message in CANONICAL_MESSAGES.items()}


def _canonicalise(exercise_name: str) -> str:
    name = exercise_name.strip()
    lower = name.lower()

    for exercise in CANONICAL_MESSAGES:
        if lower == exercise.lower():
            return exercise

    if name in _MESSAGE_TO_EXERCISE:
        return _MESSAGE_TO_EXERCISE[name]

    # Common prefixes and phrasing variations
    if lower.startswith('add child'):
        return "Child's pose breathing"
    if lower.startswith('add cat-cow'):
        return "Cat-cow flow"
    if lower.startswith('add 4-6 explosive clap push-ups') or lower.startswith('add 4-6 explosive clap push ups'):
        return "Explosive clap push-up"
    if lower.startswith('include a short power drill'):
        return "Include a short power drill to build explosiveness before returning to standard push-ups."
    if lower.startswith('flow through world'):
        return "World's greatest stretch"
    if lower.startswith('flow through thoracic'):
        return "Thoracic spine opener"
    if lower.startswith('flow through scapular'):
        return "Scapular wall slide"
    if lower.startswith('flow through cat-cow'):
        return "Cat-cow flow"
    if lower.startswith('flow through tempo push-up') or lower.startswith('run a tempo push-up set'):
        return "Tempo push-up"
    if lower.startswith('wide-grip push-up balances'):
        return "Wide-grip push-up"
    if lower.startswith('chest squeeze push-up balances'):
        return "Chest squeeze push-up"
    if lower.startswith('tempo push-up balances'):
        return "Tempo push-up"
    if lower.startswith('work in an active recovery interval'):
        return "Work in an active recovery interval-walk it off, shake out the arms, and reset your breathing before the next set."

    for exercise, message in CANONICAL_MESSAGES.items():
        if lower.startswith(exercise.lower()) or name.startswith(message):
            return exercise

    if 'this appears again' in lower:
        prefix = name.split('This appears again')[0].strip()
        if prefix.endswith('.'):
            prefix = prefix[:-1].strip()
        if prefix:
            return _canonicalise(prefix)

    return name


def render_suggestion(exercise: str, base_reason: str | None = None, confidence: float | None = None) -> dict:
    canonical_name = _canonicalise(exercise)
    if base_reason and base_reason.strip():
        message = base_reason.strip()
    else:
        message = CANONICAL_MESSAGES.get(canonical_name, canonical_name)

    result = {"exercise": canonical_name, "reason": message}
    if confidence is not None:
        result["confidence"] = confidence
        result["reason"] = f"{message} (confidence {confidence:.2f})"
    return result
