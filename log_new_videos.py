from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Set

import pandas as pd

from src.exercies.Pushup import Pushup

VIDEO_ROOT = Path('src/videos')
SKIPPED_DIR = VIDEO_ROOT / 'skipped'
VIDEO_PREFIX = 'video'
VIDEO_SUFFIX = '.mp4'
MIN_INDEX = 295


def load_processed_names() -> Set[str]:
    dataset_path = Path('exercise_dataset.csv')
    if not dataset_path.exists():
        return set()
    try:
        df = pd.read_csv(dataset_path)
    except Exception:
        return set()
    if 'video_name' not in df.columns:
        return set()
    names = set()
    for value in df['video_name'].dropna().astype(str):
        cleaned = value.strip()
        if cleaned:
            names.add(cleaned)
    return names


def candidate_videos() -> list[Path]:
    paths: list[Path] = []
    for path in VIDEO_ROOT.glob(f'{VIDEO_PREFIX}*.mp4'):
        if not path.is_file():
            continue
        if path.parent == SKIPPED_DIR:
            continue
        stem = path.stem
        digits = stem[len(VIDEO_PREFIX):]
        if digits.isdigit() and int(digits) >= MIN_INDEX:
            paths.append(path)
    return sorted(paths)


processed = load_processed_names()
paths = candidate_videos()

SKIPPED_DIR.mkdir(parents=True, exist_ok=True)

results: list[dict[str, object]] = []

for video in paths:
    if video.name in processed:
        continue
    entry: dict[str, object] = {'video': video.name}
    pushup = Pushup()
    try:
        pushup.exercise(
            str(video),
            display=False,
            show_plots=False,
            log_output=False,
        )
    except Exception as exc:  # noqa: BLE001
        target = SKIPPED_DIR / video.name
        counter = 1
        while target.exists():
            target = SKIPPED_DIR / f"{video.stem}_{counter}{video.suffix}"
            counter += 1
        try:
            shutil.move(str(video), str(target))
            entry['status'] = 'failed'
            entry['error'] = str(exc)
            entry['moved_to'] = str(target)
        except Exception as move_exc:  # noqa: BLE001
            entry['status'] = 'failed'
            entry['error'] = f"{exc} | move error: {move_exc}"
        results.append(entry)
        continue

    processed.add(video.name)
    entry['status'] = 'logged'
    results.append(entry)

Path('_tmp_log_results.json').write_text(json.dumps(results, indent=2))
