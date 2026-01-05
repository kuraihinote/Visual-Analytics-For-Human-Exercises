from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from src.exercies.Exercise import Exercise
from src.voice_assistant import VoiceAssistant

ROOT_DIR = Path(__file__).resolve().parents[2]
CSV_FILE = ROOT_DIR / "exercise_dataset.csv"
DB_PATH = ROOT_DIR / "exercise_progress.db"

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
pose_landmark_drawing_spec = mp.solutions.drawing_utils.DrawingSpec(
    thickness=5, circle_radius=2, color=(0, 0, 255)
)
pose_connection_drawing_spec = mp.solutions.drawing_utils.DrawingSpec(
    thickness=1, circle_radius=1, color=(0, 255, 0)
)

DOWN_ANGLE = 95.0  # knee angle threshold to consider the bottom of a squat
UP_ANGLE = 140.0  # knee angle threshold to consider standing up
MIN_ROM = 35.0  # degrees of knee travel to count as full ROM
TORSO_TILT_LIMIT = 20.0  # deg from vertical before we flag posture
MIN_BOTTOM_FRAMES = 1  # require some frames below the bottom threshold before counting
MIN_TOP_FRAMES = 1  # require some frames above the top threshold to finish a rep
SMOOTHING_ALPHA = 0.25  # EMA smoothing for angles to reduce jitter


def update_database_schema() -> None:
    """Ensure the ExerciseProgress table contains the analytics columns we expect."""
    added_columns: list[str] = []
    try:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(DB_PATH) as connection:
            cursor = connection.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS ExerciseProgress (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    exercise_type TEXT,
                    set_number INTEGER,
                    total_reps INTEGER,
                    time_diffs TEXT,
                    strength_indicators TEXT,
                    feedback_messages TEXT,
                    total_time REAL,
                    avg_speed REAL,
                    avg_acceleration REAL,
                    range_of_motion REAL,
                    posture_deviation REAL,
                    smoothness_score REAL,
                    fatigue_level REAL,
                    body_part_focus TEXT,
                    dominant_muscle TEXT,
                    issue_flags TEXT,
                    goal_tags TEXT,
                    recommended_next TEXT
                )
                """
            )
            cursor.execute("PRAGMA table_info(ExerciseProgress)")
            existing_columns = {column[1] for column in cursor.fetchall()}
            expected = {
                "avg_speed": "REAL",
                "avg_acceleration": "REAL",
                "range_of_motion": "REAL",
                "posture_deviation": "REAL",
                "smoothness_score": "REAL",
                "fatigue_level": "REAL",
            }
            for column, dtype in expected.items():
                if column not in existing_columns:
                    cursor.execute(f"ALTER TABLE ExerciseProgress ADD COLUMN {column} {dtype}")
                    added_columns.append(column)
        if added_columns:
            print(f"Database schema updated with columns: {', '.join(added_columns)}")
    except Exception as exc:
        print(f"Error ensuring database schema: {exc}")


class Squat(Exercise):
    set_count: Optional[int] = None
    reset_flag: bool = False

    def __init__(self) -> None:
        super().__init__()
        self.body_part_focus = "legs"
        self.goal_tags: List[str] = []
        self.voice_assistant = VoiceAssistant(enabled=True, min_interval=2.5)
        self._reset_session_state()

    def _reset_session_state(self) -> None:
        self.video_name = "squat_video"
        self.rep_times: list[float] = []
        self.time_diffs: list[float] = []
        self.speeds: list[float] = []
        self.joint_accelerations: list[float] = []
        self.rom_scores: list[float] = []
        self.deviation_scores: list[float] = []
        self.smoothness_scores: list[float] = []
        self.fatigue_levels: list[float] = []
        self.knee_angles: list[float] = []
        self.posture_samples: list[float] = []
        self.feedback_messages: list[str] = []
        self.rep_angle_buffer: list[float] = []
        self.rep_tilt_buffer: list[float] = []
        self.rep_active = False
        self.rep_count = 0
        self._ema_angle: Optional[float] = None
        self._ema_tilt: Optional[float] = None
        self._below_bottom_frames = 0
        self._above_top_frames = 0
        self._baseline_speed: Optional[float] = None  # early-set cadence for fatigue comparison

    @staticmethod
    def _mean(values: list[float]) -> float:
        return float(np.mean(values)) if values else 0.0

    @staticmethod
    def _angle(a: Tuple[int, int], b: Tuple[int, int], c: Tuple[int, int]) -> float:
        """Compute the angle ABC (in degrees) using three points."""
        ba = np.array(a, dtype=np.float32) - np.array(b, dtype=np.float32)
        bc = np.array(c, dtype=np.float32) - np.array(b, dtype=np.float32)
        cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_angle)))

    @staticmethod
    def _vertical_tilt(shoulder: Tuple[int, int], hip: Tuple[int, int]) -> float:
        """Angle of the torso relative to vertical; 0 is upright."""
        vec = np.array(hip, dtype=np.float32) - np.array(shoulder, dtype=np.float32)
        vertical = np.array([0.0, 1.0], dtype=np.float32)
        cos_angle = np.dot(vec, vertical) / (np.linalg.norm(vec) * np.linalg.norm(vertical) + 1e-6)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.degrees(np.arccos(cos_angle))
        return float(angle)

    def _add_feedback(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self.feedback_messages.append(text)
        self.voice_assistant.speak(text)

    @staticmethod
    def _window_variance(series: list[float], window: int = 5) -> float:
        if not series:
            return 0.0
        values = series[-window:]
        return float(np.var(values)) if len(values) > 1 else 0.0

    def _finalize_rep(self, timestamp: float) -> None:
        self.rep_count += 1
        self.rep_times.append(timestamp)
        self._below_bottom_frames = 0
        self._above_top_frames = 0

        if len(self.rep_times) > 1:
            time_diff = max(self.rep_times[-1] - self.rep_times[-2], 1e-6)
            self.time_diffs.append(time_diff)
            speed = 1.0 / time_diff
            self.speeds.append(speed)
            if len(self.speeds) > 1:
                accel = self.speeds[-1] - self.speeds[-2]
                self.joint_accelerations.append(accel)
                self.smoothness_scores.append(self._window_variance(self.speeds, window=5))
            else:
                self.joint_accelerations.append(0.0)
                self.smoothness_scores.append(0.0)
            if self._baseline_speed is None and len(self.speeds) >= 2:
                self._baseline_speed = float(np.mean(self.speeds[:2]))
            baseline = self._baseline_speed or max(self.speeds) or 1.0
            fatigue = 1.0 - (self.speeds[-1] / baseline) if baseline else 0.0
            fatigue = max(0.0, min(1.0, fatigue))
            self.fatigue_levels.append(fatigue)
        else:
            self.time_diffs.append(0.0)
            self.speeds.append(0.0)
            self.joint_accelerations.append(0.0)
            self.smoothness_scores.append(0.0)
            self.fatigue_levels.append(0.0)

        if self.rep_angle_buffer:
            rom = max(self.rep_angle_buffer) - min(self.rep_angle_buffer)
            self.rom_scores.append(rom)
        if self.rep_tilt_buffer:
            self.deviation_scores.append(self._mean(self.rep_tilt_buffer))

        feedback: list[str] = []
        if self.rom_scores and self.rom_scores[-1] < MIN_ROM:
            feedback.append(
                f"Rep {self.rep_count}: Go deeper—aim for knee angle change above {int(MIN_ROM)} degrees."
            )
        if self.deviation_scores and self.deviation_scores[-1] > TORSO_TILT_LIMIT:
            feedback.append(f"Rep {self.rep_count}: Keep torso upright; avoid excessive forward lean.")
        if self.smoothness_scores and self.smoothness_scores[-1] > 0.02:
            feedback.append(f"Rep {self.rep_count}: Steady your tempo to reduce wobble.")
        if self.fatigue_levels and self.fatigue_levels[-1] > 0.6:
            feedback.append(f"Rep {self.rep_count}: Power drop detected; reset briefly before the next rep.")

        if feedback:
            self._add_feedback(" ".join(feedback))

        self.rep_angle_buffer.clear()
        self.rep_tilt_buffer.clear()
        self.rep_active = False

    def exercise(
        self,
        source,
        body_part_focus: Optional[str] = None,
        goal_tags: Optional[List[str]] = None,
        display: bool = True,
        max_duration: Optional[float] = None,
        log_output: bool = False,
    ) -> Optional[Dict[str, object]]:
        if body_part_focus:
            self.body_part_focus = body_part_focus
        if goal_tags is not None:
            self.goal_tags = goal_tags

        self._reset_session_state()

        if isinstance(source, (str, Path)):
            self.video_name = Path(str(source)).name
        else:
            self.video_name = f"source_{source}"

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"Error opening video source: {source}")
            return None

        start_wall_time = time.time()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            timestamp = (timestamp_ms / 1000.0) if timestamp_ms and timestamp_ms > 0 else time.time()

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image_rgb)

            if results.pose_landmarks:
                h, w, _ = frame.shape
                lm = results.pose_landmarks.landmark

                def to_xy(idx: int) -> Optional[Tuple[int, int]]:
                    if idx >= len(lm):
                        return None
                    return int(lm[idx].x * w), int(lm[idx].y * h)

                hip = to_xy(mp_pose.PoseLandmark.LEFT_HIP.value) or to_xy(mp_pose.PoseLandmark.RIGHT_HIP.value)
                knee = to_xy(mp_pose.PoseLandmark.LEFT_KNEE.value) or to_xy(mp_pose.PoseLandmark.RIGHT_KNEE.value)
                ankle = to_xy(mp_pose.PoseLandmark.LEFT_ANKLE.value) or to_xy(mp_pose.PoseLandmark.RIGHT_ANKLE.value)
                shoulder = to_xy(mp_pose.PoseLandmark.LEFT_SHOULDER.value) or to_xy(
                    mp_pose.PoseLandmark.RIGHT_SHOULDER.value
                )

                if hip and knee and ankle and shoulder:
                    knee_angle_raw = self._angle(hip, knee, ankle)
                    torso_tilt_raw = self._vertical_tilt(shoulder, hip)

                    # EMA smoothing to damp jitter
                    if self._ema_angle is None:
                        self._ema_angle = knee_angle_raw
                    else:
                        self._ema_angle = SMOOTHING_ALPHA * knee_angle_raw + (1 - SMOOTHING_ALPHA) * self._ema_angle

                    if self._ema_tilt is None:
                        self._ema_tilt = torso_tilt_raw
                    else:
                        self._ema_tilt = SMOOTHING_ALPHA * torso_tilt_raw + (1 - SMOOTHING_ALPHA) * self._ema_tilt

                    knee_angle = float(self._ema_angle)
                    torso_tilt = float(self._ema_tilt)
                    self.knee_angles.append(knee_angle)
                    self.posture_samples.append(torso_tilt)
                    self.rep_angle_buffer.append(knee_angle)
                    self.rep_tilt_buffer.append(torso_tilt)

                    if knee_angle < DOWN_ANGLE:
                        self._below_bottom_frames += 1
                    else:
                        self._below_bottom_frames = 0

                    if knee_angle > UP_ANGLE:
                        self._above_top_frames += 1
                    else:
                        self._above_top_frames = 0

                    if self._below_bottom_frames >= MIN_BOTTOM_FRAMES:
                        self.rep_active = True

                    if self.rep_active and (
                        self._above_top_frames >= MIN_TOP_FRAMES
                        or (
                            self.rep_angle_buffer
                            and (max(self.rep_angle_buffer) - min(self.rep_angle_buffer) >= MIN_ROM)
                            and knee_angle > (UP_ANGLE - 5.0)
                        )
                    ):
                        self._finalize_rep(timestamp)

                if display:
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=pose_landmark_drawing_spec,
                        connection_drawing_spec=pose_connection_drawing_spec,
                    )
                    cv2.putText(
                        frame,
                        f"Squats: {self.rep_count}",
                        (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                    )
                    if self.feedback_messages:
                        cv2.putText(
                            frame,
                            self.feedback_messages[-1][:60],
                            (30, 90),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 255, 0),
                            2,
                        )
                    cv2.imshow("Squat Analysis", frame)
                    if cv2.waitKey(10) & 0xFF == ord("q"):
                        break

            if max_duration is not None:
                if timestamp_ms and timestamp_ms > max_duration * 1000:
                    break
                if not timestamp_ms and (time.time() - start_wall_time) >= max_duration:
                    break

        cap.release()
        if display:
            cv2.destroyAllWindows()

        summary = self._finalize_session()
        return summary

    def _finalize_session(self) -> Dict[str, object]:
        total_time = sum([v for v in self.time_diffs if v > 0])
        avg_speed = self._mean(self.speeds)
        avg_acceleration = self._mean(self.joint_accelerations)
        avg_rom = self._mean(self.rom_scores)
        avg_posture = self._mean(self.deviation_scores)
        avg_smoothness = self._mean(self.smoothness_scores)
        avg_fatigue = self._mean(self.fatigue_levels)

        issues: list[str] = []
        if avg_rom and avg_rom < MIN_ROM:
            issues.append("Limited range of motion")
        if avg_posture and avg_posture > TORSO_TILT_LIMIT:
            issues.append("Forward torso lean")
        if avg_fatigue and avg_fatigue > 0.4:
            issues.append("Elevated fatigue")
        if avg_smoothness and avg_smoothness > 0.02:
            issues.append("Inconsistent tempo")

        session_profile = {
            "body_part": self.body_part_focus,
            "goal_tags": self.goal_tags,
            "avg_speed": avg_speed,
            "avg_acceleration": avg_acceleration,
            "range_of_motion": avg_rom,
            "posture_deviation": avg_posture,
            "smoothness_score": avg_smoothness,
            "fatigue_level": avg_fatigue,
            "total_time": total_time,
            "dominant_muscle": "legs",
            "issues": issues,
            "reps": self.rep_count,
            "total_reps": self.rep_count,
            "all_feedback": list(self.feedback_messages),
            "video_name": self.video_name,
            "grade": None,
            "avg_metrics": {
                "avg_speed": avg_speed,
                "avg_acceleration": avg_acceleration,
                "range_of_motion": avg_rom,
                "posture_deviation": avg_posture,
                "smoothness_score": avg_smoothness,
                "fatigue_level": avg_fatigue,
            },
            "intervals": [v for v in self.time_diffs if v > 0],
            "strength_series": [{"rep": idx + 1, "strength": s} for idx, s in enumerate(self.speeds)],
            "recommendations": [],
            "flagged_feedback": list(self.feedback_messages),
            "trend_messages": [],
            "log": [],
        }

        self._save_to_csv(session_profile, recommendations=[])
        self._save_to_db(session_profile, recommendations=[])

        print(
            f"Squat session summary - Reps: {self.rep_count}, "
            f"Avg speed: {avg_speed:.2f} reps/s, ROM: {avg_rom:.2f} deg, "
            f"Posture deviation: {avg_posture:.2f} deg, Fatigue: {avg_fatigue:.2f}"
        )
        if issues:
            print("Issues detected: " + "; ".join(issues))
        return session_profile

    def _save_to_csv(self, session_profile: Dict[str, object], recommendations: List[Dict[str, str]]) -> None:
        data = {
            "video_name": [getattr(self, "video_name", "squat_video")],
            "body_part_focus": [session_profile.get("body_part", "legs")],
            "goal_tags": ["|".join(session_profile.get("goal_tags", []))],
            "avg_shoulder_angle": [0.0],
            "avg_elbow_angle": [0.0],
            "avg_knee_angle": [self._mean(self.knee_angles)],
            "avg_hip_angle": [0.0],
            "avg_speed": [session_profile.get("avg_speed", 0.0)],
            "total_reps": [self.rep_count],
            "avg_acceleration": [session_profile.get("avg_acceleration", 0.0)],
            "range_of_motion": [session_profile.get("range_of_motion", 0.0)],
            "posture_deviation": [session_profile.get("posture_deviation", 0.0)],
            "smoothness_score": [session_profile.get("smoothness_score", 0.0)],
            "fatigue_level": [session_profile.get("fatigue_level", 0.0)],
            "dominant_muscle": ["legs"],
            "issue_flags": ['; '.join(session_profile.get("issues", []))],
            "recommended_next": ['; '.join(f"{item['exercise']} ({item['reason']})" for item in recommendations)],
        }

        df = None
        if CSV_FILE.exists():
            try:
                import pandas as pd

                df = pd.read_csv(CSV_FILE)
            except Exception:
                df = None
        try:
            import pandas as pd

            new_df = pd.DataFrame(data)
            if df is not None and set(new_df.columns).issubset(df.columns):
                new_df.to_csv(CSV_FILE, mode="a", header=False, index=False)
            elif df is not None:
                combined = pd.concat([df, new_df], ignore_index=True)
                combined.to_csv(CSV_FILE, index=False)
            else:
                new_df.to_csv(CSV_FILE, index=False)
            print(f"Session data saved to {CSV_FILE}")
        except Exception as exc:
            print(f"Could not save squat session to CSV: {exc}")

    def _next_set_number(self) -> int:
        """Get the next set number from the database to avoid collisions across sessions."""
        update_database_schema()
        try:
            with sqlite3.connect(DB_PATH) as connection:
                cursor = connection.cursor()
                cursor.execute(
                    "SELECT COALESCE(MAX(set_number), 0) FROM ExerciseProgress WHERE exercise_type = ?",
                    ("squat",),
                )
                max_set = cursor.fetchone()[0] or 0
                return max_set + 1
        except Exception:
            return 1

    def _save_to_db(self, session_profile: Dict[str, object], recommendations: List[Dict[str, str]]) -> Optional[int]:
        update_database_schema()
        try:
            with sqlite3.connect(DB_PATH) as connection:
                cursor = connection.cursor()

                if Squat.reset_flag:
                    set_number = 1
                    Squat.reset_flag = False
                else:
                    set_number = Squat.set_count or self._next_set_number()

                intervals = [value for value in self.time_diffs if value > 0]
                time_diff_str = ",".join(f"{value:.4f}" for value in intervals) if intervals else "0"
                strength_str = ",".join(f"{value:.4f}" for value in self.speeds) if self.speeds else "0"
                feedback_str = "|".join(self.feedback_messages)
                total_time = session_profile.get("total_time", sum(intervals))

                body_part = session_profile.get("body_part", "legs")
                goal_tags_str = "|".join(session_profile.get("goal_tags", []))
                issue_flags_str = '; '.join(session_profile.get("issues", []))
                dominant_muscle = session_profile.get("dominant_muscle", "legs")
                recommended_str = '; '.join(f"{item['exercise']} ({item['reason']})" for item in recommendations)

                cursor.execute(
                    """
                    INSERT INTO ExerciseProgress (
                        exercise_type,
                        set_number,
                        total_reps,
                        time_diffs,
                        strength_indicators,
                        feedback_messages,
                        total_time,
                        avg_speed,
                        avg_acceleration,
                        range_of_motion,
                        posture_deviation,
                        smoothness_score,
                        fatigue_level,
                        body_part_focus,
                        dominant_muscle,
                        issue_flags,
                        goal_tags,
                        recommended_next
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "squat",
                        set_number,
                        self.rep_count,
                        time_diff_str,
                        strength_str,
                        feedback_str,
                        total_time,
                        session_profile.get("avg_speed", 0.0),
                        session_profile.get("avg_acceleration", 0.0),
                        session_profile.get("range_of_motion", 0.0),
                        session_profile.get("posture_deviation", 0.0),
                        session_profile.get("smoothness_score", 0.0),
                        session_profile.get("fatigue_level", 0.0),
                        body_part,
                        dominant_muscle,
                        issue_flags_str,
                        goal_tags_str,
                        recommended_str,
                    ),
                )
                connection.commit()
            Squat.set_count = (set_number or 0) + 1
            print(f"Squat data saved to set {set_number} in the database.")
            return set_number
        except Exception as exc:
            print(f"Error saving squat session to database: {exc}")
            return None
