from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable, Set

import pandas as pd

from src.exercies.Pushup import Pushup

VIDEO_ROOT = Path("src/videos")
SKIPPED_DIR = VIDEO_ROOT / "skipped"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}

def load_processed_names() -> Set[str]:
    dataset_path = Path("exercise_dataset.csv")
    if not dataset_path.exists():
        return set()
    try:
        df = pd.read_csv(dataset_path)
    except Exception:
        return set()
    if "video_name" not in df.columns:
        return set()
    names = set()
    for value in df["video_name"].dropna().astype(str):
        cleaned = value.strip()
        if cleaned:
            names.add(cleaned)
    return names

def iter_video_files() -> Iterable[Path]:
    if not VIDEO_ROOT.exists():
        return []
    for path in VIDEO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if path.parent == SKIPPED_DIR:
            continue
        if path.suffix.lower() not in VIDEO_EXTS:
            continue
        yield path

def process_videos() -> None:
    processed = load_processed_names()
    new_sessions = 0
    failures = 0

    SKIPPED_DIR.mkdir(parents=True, exist_ok=True)

    for video in sorted(iter_video_files()):
        if video.name in processed:
            continue
        print(f"[LOG] Processing {video}")
        pushup = Pushup()
        try:
            pushup.exercise(
                str(video),
                display=False,
                show_plots=False,
                log_output=False,
            )
        except Exception as exc:  # noqa: BLE001
            failures += 1
            target = SKIPPED_DIR / video.name
            counter = 1
            while target.exists():
                target = SKIPPED_DIR / f"{video.stem}_{counter}{video.suffix}"
                counter += 1
            print(f"[WARN] Failed on {video}: {exc}. Moving to {target}")
            try:
                shutil.move(str(video), str(target))
            except Exception as move_exc:  # noqa: BLE001
                print(f"[ERROR] Could not move {video}: {move_exc}")
            continue

        processed.add(video.name)
        new_sessions += 1

    print(f"[RESULT] Logged {new_sessions} new sessions; {failures} failures moved to 'skipped'.")


if __name__ == "__main__":
    process_videos()
