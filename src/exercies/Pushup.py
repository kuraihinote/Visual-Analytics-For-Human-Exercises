import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional, List, Union

import cv2
import joblib
import matplotlib.pyplot as plt
try:
    import mediapipe as mp
except ImportError as exc:
    mp = None
    MEDIAPIPE_IMPORT_ERROR = exc
else:
    MEDIAPIPE_IMPORT_ERROR = None
import numpy as np
import pandas as pd

try:
    from tensorflow.keras.models import load_model
except ImportError:
    load_model = None

from src.exercies.Exercise import Exercise
from src.recommendation import BODY_PART_ALIASES, DEFAULT_BODY_PART
from src.voice_assistant import VoiceAssistant

ROOT_DIR = Path(__file__).resolve().parents[2]
CSV_FILE = ROOT_DIR / "exercise_dataset.csv"
DB_PATH = ROOT_DIR / "exercise_progress.db"
MODEL_PATH = ROOT_DIR / "muscle_engagement_model.h5"
BODY_PART_ALIASES = {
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
    "abs": "core"
}
DEFAULT_BODY_PART = "upper_body"
SCALER_PATH = ROOT_DIR / "pose_scaler.pkl"

if mp is not None:
    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    pose_landmark_drawing_spec = mp_drawing.DrawingSpec(thickness=5, circle_radius=2, color=(0, 0, 255))
    pose_connection_drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1, color=(0, 255, 0))
else:
    mp_drawing = None
    mp_pose = None
    pose = None
    pose_landmark_drawing_spec = None
    pose_connection_drawing_spec = None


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


class Pushup(Exercise):
    set_count: Optional[int] = None
    reset_flag: bool = False
    _model_cache = None
    _scaler_cache = None

    @staticmethod
    def _mean(values: list[float]) -> float:
        return float(np.mean(values)) if values else 0.0

    def __init__(self) -> None:
        super().__init__()
        self.body_part_focus = DEFAULT_BODY_PART
        self.goal_tags: List[str] = []
        self.session_issues: List[str] = []
        self.recommender_mode: str = 'rule'
        self.learned_model_path: Optional[str] = None
        self.muscle_model = None
        self.pose_scaler = None
        self.latest_frame_timestamp: Optional[float] = None
        self.session_summary: dict[str, object] = {}
        self._reset_session_state()
        self._load_optional_models()
        self.voice_assistant = VoiceAssistant(enabled=True, min_interval=2.5)
        if MEDIAPIPE_IMPORT_ERROR is not None:
            print('WARNING: Mediapipe is not installed; real-time pose tracking is unavailable.')

    def _reset_session_state(self) -> None:
        self.current_angle = 0.0
        self.video_name = "unknown_source"
        self.performedPushUp = False
        self.scount = 0
        self.rep_times: list[float] = []
        self.time_diffs: list[float] = []
        self.strength_indicator: list[float] = []
        self.feedback_messages: list[str] = []
        self.angles: list[float] = []
        self.speeds: list[float] = []
        self.joint_accelerations: list[float] = []
        self.rom_scores: list[float] = []
        self.deviation_scores: list[float] = []
        self.smoothness_scores: list[float] = []
        self.fatigue_levels: list[float] = []
        self.session_issues = []
        self.engagement_history = {
            "chest": [],
            "arms": [],
            "core": [],
            "legs": [],
        }
        self.latest_frame_timestamp = None
        self.session_summary = {}

    def _load_optional_models(self) -> None:
        if load_model is None:
            print("WARNING: TensorFlow is not installed; muscle engagement predictions disabled.")
            return
        if Pushup._model_cache is not None and Pushup._scaler_cache is not None:
            self.muscle_model = Pushup._model_cache
            self.pose_scaler = Pushup._scaler_cache
            return
        if not MODEL_PATH.exists() or not SCALER_PATH.exists():
            print("WARNING: Muscle engagement model files are missing; predictions disabled.")
            return
        try:
            Pushup._model_cache = load_model(MODEL_PATH)
            Pushup._scaler_cache = joblib.load(SCALER_PATH)
            self.muscle_model = Pushup._model_cache
            self.pose_scaler = Pushup._scaler_cache
        except Exception as exc:
            print(f"WARNING: Could not load muscle engagement model: {exc}")
            Pushup._model_cache = None
            Pushup._scaler_cache = None

    def set_body_part_focus(self, body_part: Optional[str]) -> None:
        if not body_part:
            return
        normalized = BODY_PART_ALIASES.get(body_part.lower(), body_part.lower())
        self.body_part_focus = normalized

    def set_goal_tags(self, goal_tags: Optional[List[str]]) -> None:
        if not goal_tags:
            self.goal_tags = []
            return
        cleaned: List[str] = []
        for tag in goal_tags:
            if not tag:
                continue
            cleaned.append(tag.strip().lower())
        self.goal_tags = cleaned


    def set_recommender_mode(self, mode: Optional[str], learned_model_path: Optional[str] = None) -> None:
        if mode:
            self.recommender_mode = mode.lower()
        if learned_model_path:
            self.learned_model_path = learned_model_path


    @classmethod
    def initialize_set_count(cls) -> None:
        if cls.reset_flag:
            cls.set_count = 1
            print("Set count initialized to 1 after reset.")
            return
        update_database_schema()
        try:
            with sqlite3.connect(DB_PATH) as connection:
                cursor = connection.cursor()
                cursor.execute("SELECT MAX(set_number) FROM ExerciseProgress")
                result = cursor.fetchone()
            cls.set_count = (result[0] or 0) + 1
            print(f"Set count initialized to {cls.set_count}.")
        except Exception as exc:
            print(f"Error initializing set count: {exc}")
            cls.set_count = 1

    @classmethod
    def reset_set_count(cls) -> None:
        cls.set_count = 1
        cls.reset_flag = True
        print("Set count has been reset to 1.")

    def draw_level_bar(self, image: np.ndarray, angle: float) -> None:
        height, width, _ = image.shape
        bar_width = 40
        bar_height = 300
        bar_x = width - bar_width - 20
        bar_y = (height - bar_height) // 2

        cv2.rectangle(image, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (255, 255, 255), 2)

        normalized = max(0.0, min(angle, 120.0)) / 120.0
        fill_height = int(normalized * bar_height)
        cv2.rectangle(
            image,
            (bar_x, bar_y + bar_height - fill_height),
            (bar_x + bar_width, bar_y + bar_height),
            (0, 255, 0),
            -1,
        )

    def predict_muscle_engagement(self, pose_landmarks) -> Optional[Dict[str, float]]:
        if self.muscle_model is None or self.pose_scaler is None:
            return None

        pose_vector: list[float] = []
        for landmark in pose_landmarks.landmark:
            pose_vector.extend([landmark.x, landmark.y, landmark.z])

        if len(pose_vector) < 72:
            return None

        pose_array = np.array(pose_vector[:72]).reshape(1, -1)
        pose_scaled = self.pose_scaler.transform(pose_array)
        prediction = self.muscle_model.predict(pose_scaled, verbose=0)[0]

        return {
            "chest": round(float(prediction[0]), 3),
            "arms": round(float(prediction[1]), 3),
            "core": round(float(prediction[2]), 3),
            "legs": round(float(prediction[3]), 3),
        }

    def update_pushup_count(self, timestamp: Optional[float] = None) -> None:
        current_time = timestamp if timestamp is not None else time.time()
        self.scount += 1
        self.rep_times.append(current_time)
        self.performedPushUp = False
        print(f"Pushup count: {self.scount}")

        if len(self.rep_times) > 1:
            time_diff = max(self.rep_times[-1] - self.rep_times[-2], 0.0)
            self.time_diffs.append(time_diff)

            speed = 1.0 / max(time_diff, 1e-6)
            self.speeds.append(speed)
            self.strength_indicator.append(speed)

            self.angles.append(self.current_angle)
            if len(self.angles) > 1:
                rom = max(self.angles[-10:]) - min(self.angles[-10:])
                self.rom_scores.append(rom)
            deviation = abs(90.0 - self.current_angle)
            self.deviation_scores.append(deviation)

            if len(self.speeds) > 1:
                acceleration = self.speeds[-1] - self.speeds[-2]
                self.joint_accelerations.append(acceleration)
                smoothness = float(np.var(self.speeds))
            else:
                smoothness = 0.0
            self.smoothness_scores.append(smoothness)

            max_speed = max(self.speeds) if self.speeds else 1.0
            fatigue = 1.0 - (self.speeds[-1] / max_speed) if max_speed else 0.0
            self.fatigue_levels.append(fatigue)

            feedback: list[str] = []

            if time_diff > 2.6:
                feedback.append(
                    f"Rep {self.scount}: Tempo slowed ({time_diff:.2f}s); drive up sooner to stay explosive."
                )
            elif 0 < time_diff < 0.85:
                feedback.append(
                    f"Rep {self.scount}: Tempo rushed ({time_diff:.2f}s); control the descent for full engagement."
                )

            if self.current_angle < 75:
                feedback.append(f"Rep {self.scount}: Core sag detected-brace and keep hips level.")
            elif self.current_angle > 105:
                feedback.append(f"Rep {self.scount}: Hips hiking-drive your chest forward to stay in a straight line.")

            if smoothness > 0.05:
                feedback.append(f"Rep {self.scount}: Pace oscillation noted; aim for a steadier rhythm.")

            if fatigue > 0.6:
                feedback.append(f"Rep {self.scount}: Power drop detected; consider a brief reset before continuing.")

            joined_feedback = " ".join(feedback).strip()
            self.feedback_messages.append(joined_feedback)
            if joined_feedback:
                self.voice_assistant.speak(joined_feedback)
        else:
            self.time_diffs.append(0.0)
            self.strength_indicator.append(1.0)
            self.angles.append(self.current_angle)
            self.rom_scores.append(0.0)
            deviation = abs(90.0 - self.current_angle)
            self.deviation_scores.append(deviation)
            self.smoothness_scores.append(0.0)
            self.fatigue_levels.append(0.0)

            first_rep_feedback: list[str] = []
            if self.current_angle < 75:
                first_rep_feedback.append(
                    f"Rep {self.scount}: Engage glutes and core-hips are dropping at the bottom."
                )
            elif self.current_angle > 105:
                first_rep_feedback.append(
                    f"Rep {self.scount}: Keep shoulders over wrists-avoid lifting hips into a pike."
                )

            joined_feedback = " ".join(first_rep_feedback).strip()
            self.feedback_messages.append(joined_feedback)
            if joined_feedback:
                self.voice_assistant.speak(joined_feedback)

    def draw_angles(self, image: np.ndarray, angle: float, position: tuple[int, int], color: tuple[int, int, int]) -> None:
        cv2.putText(image, f"Angle: {int(angle)}", position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

    def _next_set_number(self) -> int:
        """
        Compute the next set number from the database for push-ups to avoid collisions
        when restarting the app. Falls back to 1 on error.
        """
        update_database_schema()
        try:
            with sqlite3.connect(DB_PATH) as connection:
                cursor = connection.cursor()
                cursor.execute(
                    "SELECT COALESCE(MAX(set_number), 0) FROM ExerciseProgress WHERE exercise_type = ?",
                    ("pushup",),
                )
                max_set = cursor.fetchone()[0] or 0
                return max_set + 1
        except Exception:
            return 1

    def process_frame(self, image: np.ndarray, timestamp: Optional[float] = None) -> np.ndarray:
        if pose is None:
            raise RuntimeError('mediapipe is required for pushup tracking. Install mediapipe (requires Python 3.9-3.12).')
        self.latest_frame_timestamp = timestamp
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=pose_landmark_drawing_spec,
                connection_drawing_spec=pose_connection_drawing_spec,
            )

            engagement = self.predict_muscle_engagement(results.pose_landmarks)
            if engagement:
                y = 150
                for muscle, value in engagement.items():
                    self.engagement_history[muscle].append(value)
                    cv2.putText(
                        image,
                        f"{muscle.capitalize()}: {value}",
                        (50, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2,
                    )
                    y += 30

            landmarks = results.pose_landmarks.landmark
            left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
            left_elbow = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW]
            left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]

            shoulder_to_elbow = np.array([left_elbow.x - left_shoulder.x, left_elbow.y - left_shoulder.y], dtype=np.float32)
            elbow_to_wrist = np.array([left_wrist.x - left_elbow.x, left_wrist.y - left_elbow.y], dtype=np.float32)

            numerator = float(np.dot(shoulder_to_elbow, elbow_to_wrist))
            denominator = float(np.linalg.norm(shoulder_to_elbow) * np.linalg.norm(elbow_to_wrist))
            if denominator > 0:
                cosine_angle = max(min(numerator / denominator, 1.0), -1.0)
                self.current_angle = float(np.degrees(np.arccos(cosine_angle)))

                if self.current_angle < 80 and not self.performedPushUp:
                    self.performedPushUp = True
                elif self.current_angle > 100 and self.performedPushUp:
                    print("Push-up counted!")
                    self.update_pushup_count(timestamp=self.latest_frame_timestamp)

            angle_color = (0, 255, 0) if 80 <= self.current_angle <= 100 else (0, 0, 255)
            # Keep color feedback aligned with the rep thresholds (80 deg down, 100 deg up)
            self.draw_angles(image, self.current_angle, (50, 50), angle_color)

        if self.scount > 0 and self.feedback_messages:
            feedback_text = self.feedback_messages[-1]
            if feedback_text:
                cv2.putText(image, feedback_text, (10, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.putText(image, f"Reps: {self.scount}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
        self.draw_level_bar(image, self.current_angle)

        return image

    def save_to_csv(self, session_profile: Dict[str, object], recommendations: List[Dict[str, str]]) -> None:
        body_part = session_profile.get("body_part", DEFAULT_BODY_PART)
        goal_tags_str = "|".join(session_profile.get("goal_tags", []))
        issue_flags_str = '; '.join(session_profile.get("issues", []))
        recommended_str = '; '.join(
            f"{item['exercise']} ({item['reason']})" for item in recommendations
        )
        dominant_muscle = session_profile.get("dominant_muscle", "unknown")

        data = {
            "video_name": [self.video_name],
            "body_part_focus": [body_part],
            "goal_tags": [goal_tags_str],
            "avg_shoulder_angle": [self._mean(self.angles)],
            "avg_elbow_angle": [self._mean(self.strength_indicator)],
            "avg_knee_angle": [0.0],
            "avg_hip_angle": [0.0],
            "avg_speed": [session_profile.get("avg_speed", self._mean(self.speeds))],
            "total_reps": [self.scount],
            "avg_acceleration": [session_profile.get("avg_acceleration", self._mean(self.joint_accelerations))],
            "range_of_motion": [session_profile.get("range_of_motion", self._mean(self.rom_scores))],
            "posture_deviation": [session_profile.get("posture_deviation", self._mean(self.deviation_scores))],
            "smoothness_score": [session_profile.get("smoothness_score", self._mean(self.smoothness_scores))],
            "fatigue_level": [session_profile.get("fatigue_level", self._mean(self.fatigue_levels))],
            "dominant_muscle": [dominant_muscle],
            "issue_flags": [issue_flags_str],
            "recommended_next": [recommended_str],
        }

        df = pd.DataFrame(data)
        required_columns = list(data.keys())

        existing_df = pd.DataFrame()
        if CSV_FILE.exists():
            try:
                existing_df = pd.read_csv(CSV_FILE)
            except Exception:
                existing_df = pd.DataFrame()

        if not existing_df.empty and set(required_columns).issubset(existing_df.columns):
            df.to_csv(CSV_FILE, mode="a", header=False, index=False)
            print(f"Session data appended to {CSV_FILE}")
            return

        if not existing_df.empty:
            for column in required_columns:
                if column not in existing_df.columns:
                    existing_df[column] = ''
            for column in existing_df.columns:
                if column not in required_columns:
                    df[column] = ''
            combined = pd.concat(
                [existing_df[required_columns], df[required_columns]],
                ignore_index=True,
            )
        else:
            combined = df[required_columns]

        combined.to_csv(CSV_FILE, index=False)
        print(f"Session data written with refreshed header to {CSV_FILE}")

    @staticmethod
    def _compute_session_grade(avg_posture: float, avg_fatigue: float, avg_speed: float, avg_rom: float) -> str:
        score = 0
        if avg_posture < 12:
            score += 30
        elif avg_posture < 18:
            score += 20
        else:
            score += 10
        if avg_fatigue < 0.2:
            score += 25
        elif avg_fatigue < 0.35:
            score += 15
        else:
            score += 5
        if avg_speed > 0.6:
            score += 25
        elif avg_speed > 0.4:
            score += 15
        else:
            score += 5
        if avg_rom > 12:
            score += 20
        elif avg_rom > 8:
            score += 10
        else:
            score += 5
        if score >= 80:
            return 'A'
        if score >= 60:
            return 'B'
        return 'C'

    @staticmethod
    def evaluate_trends_over_time(log_output: bool = True) -> list[str]:
        lines: list[str] = []

        def log(message: str) -> None:
            if log_output:
                print(message)
            lines.append(message)

        if not CSV_FILE.exists():
            log("\nTrend analysis skipped: no history available.")
            return lines
        try:
            df = pd.read_csv(CSV_FILE)
        except Exception as exc:
            log(f"\nTrend analysis error: {exc}")
            return lines

        if len(df) < 4:
            log("\nTrend analysis skipped: need at least 4 sets.")
            return lines

        numeric_columns = [
            "range_of_motion",
            "posture_deviation",
            "fatigue_level",
            "avg_speed",
            "smoothness_score",
        ]
        for column in numeric_columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

        current = df.iloc[-1]
        last_three = df.iloc[-4:-1]

        metrics = {
            "range_of_motion": "Range of motion",
            "posture_deviation": "Posture deviation",
            "fatigue_level": "Fatigue level",
            "avg_speed": "Speed",
            "smoothness_score": "Smoothness",
        }

        log("\nProgress trend analysis (last three sets vs current):")
        for column, label in metrics.items():
            past_avg = last_three[column].mean()
            now = current[column]
            if np.isnan(past_avg) or np.isnan(now):
                log(f"- {label}: insufficient data for comparison.")
                continue

            if column in {"fatigue_level", "posture_deviation", "smoothness_score"}:
                if now < past_avg:
                    log(f"- {label} improved (lower is better): {past_avg:.2f} -> {now:.2f}")
                else:
                    log(f"- {label} worsened: {past_avg:.2f} -> {now:.2f}")
            else:
                if now > past_avg:
                    log(f"- {label} improved: {past_avg:.2f} -> {now:.2f}")
                else:
                    log(f"- {label} decreased: {past_avg:.2f} -> {now:.2f}")

        return lines

    def finish_analysis(self, show_plots: bool = True, *, log_output: bool = True) -> dict[str, object]:
        lines: list[str] = []

        def log(message: str = "") -> None:
            if log_output:
                print(message)
            lines.append(message)

        log("\nAnalysis finished.")
        log(f"Total number of reps: {self.scount}")

        if self.scount == 0:
            log("No push-ups detected. Skipping persistence.")
            summary = {
                "video_name": self.video_name,
                "total_reps": 0,
                "intervals": [],
                "intervals_formatted": [],
                "total_time": 0.0,
                "strength_series": [],
                "flagged_feedback": [],
                "all_feedback": list(self.feedback_messages),
                "issues": [],
                "avg_metrics": {
                    "avg_speed": 0.0,
                    "avg_acceleration": 0.0,
                    "range_of_motion": 0.0,
                    "posture_deviation": 0.0,
                    "smoothness_score": 0.0,
                    "fatigue_level": 0.0,
                },
                "avg_engagement": {},
                "dominant_muscle": "unknown",
                "session_profile": {},
                "recommendations": [],
                "grade": None,
                "trend_messages": [],
                "log": list(lines),
                "saved_set_number": None,
                "recommendation_error": None,
            }
            self.session_issues = []
            self.session_summary = summary
            return summary

        intervals = [value for value in self.time_diffs if value > 0]
        formatted_intervals = [round(value, 2) for value in intervals]
        log(f"Time taken to complete each rep (sec): {formatted_intervals}")
        total_time = float(sum(intervals))
        log(f"Total time taken to complete pushups: {total_time:.2f} seconds")

        strength_series: list[dict[str, object]] = []
        for index, strength in enumerate(self.strength_indicator, start=1):
            previous = self.strength_indicator[index - 2] if index > 1 else strength
            trend = "increased" if strength >= previous else "decreased"
            log(f"Strength at rep {index}: {strength:.2f} ({trend})")
            strength_series.append({
                "rep": index,
                "strength": float(strength),
                "trend": trend,
            })

        log("\nGraph analysis feedback:")
        unique_feedback: list[str] = []
        for message in self.feedback_messages:
            cleaned = message.strip()
            if not cleaned:
                continue
            if cleaned not in unique_feedback:
                unique_feedback.append(cleaned)
                log(cleaned)

        if not unique_feedback:
            log("No real-time form corrections were triggered this set.")

        flagged_feedback = unique_feedback

        avg_speed = self._mean(self.speeds)
        avg_acceleration = self._mean(self.joint_accelerations)
        avg_rom = self._mean(self.rom_scores)
        avg_posture = self._mean(self.deviation_scores)
        avg_smoothness = self._mean(self.smoothness_scores)
        avg_fatigue = self._mean(self.fatigue_levels)

        derived_issues: list[str] = []
        if avg_rom and avg_rom < 12:
            derived_issues.append("Limited range of motion")
        if avg_posture and avg_posture > 12:
            derived_issues.append("High posture deviation")
        if avg_fatigue and avg_fatigue > 0.4:
            derived_issues.append("Elevated fatigue")
        if avg_smoothness and avg_smoothness > 0.02:
            derived_issues.append("Inconsistent tempo")

        all_issues = flagged_feedback + derived_issues
        self.session_issues = all_issues

        avg_engagement: dict[str, float] = {}
        if self.engagement_history["chest"]:
            log("\nAverage muscle engagement:")
            for muscle, scores in self.engagement_history.items():
                mean_val = round(float(np.mean(scores)), 3)
                avg_engagement[muscle] = mean_val
                log(f"{muscle.capitalize()}: {mean_val}")
        else:
            log("No muscle engagement data was collected.")

        dominant_muscle = max(avg_engagement, key=avg_engagement.get) if avg_engagement else "unknown"

        session_profile = {
            "body_part": self.body_part_focus or DEFAULT_BODY_PART,
            "goal_tags": self.goal_tags,
            "avg_speed": avg_speed,
            "avg_acceleration": avg_acceleration,
            "range_of_motion": avg_rom,
            "posture_deviation": avg_posture,
            "smoothness_score": avg_smoothness,
            "fatigue_level": avg_fatigue,
            "total_time": total_time,
            "dominant_muscle": dominant_muscle,
            "issues": all_issues,
            "reps": self.scount,
        }

        if show_plots:
            self.plot_analysis()

        recommendations: list[dict[str, str]] = []
        recommendation_error: Optional[str] = None
        try:
            from src.recommender_factory import get_recommender

            engine = get_recommender(self.recommender_mode, DB_PATH, self.learned_model_path)
            recommendations = engine.suggest(
                goal=session_profile["body_part"],
                session_profile=session_profile,
            )
        except Exception as exc:
            recommendation_error = str(exc)
            log(f"Recommendation engine error: {exc}")

        if recommendations:
            log("\nAI trainer recommendation:")
            for item in recommendations:
                log(f"- {item['exercise']}: {item['reason']}")
        else:
            log("\nNo recommendation generated (insufficient data).")

        grade = self._compute_session_grade(avg_posture, avg_fatigue, avg_speed, avg_rom)
        log('\nSession summary:')
        log(f'- Grade: {grade}')
        log(f'- Avg speed: {avg_speed:.2f} reps/s | Range of motion: {avg_rom:.2f} deg')
        log(f'- Posture deviation: {avg_posture:.2f} deg | Fatigue level: {avg_fatigue:.2f}')
        if all_issues:
            log(f"- Focus next: {all_issues[0]}")

        self.save_to_csv(session_profile, recommendations)
        saved_set = self.save_to_database(session_profile, recommendations)

        if saved_set and saved_set % 5 == 0:
            Pushup.recommend_from_history(
                min_sets=5,
                goal=session_profile["body_part"],
                mode=self.recommender_mode,
                model_path=self.learned_model_path,
            )

        trend_messages = Pushup.evaluate_trends_over_time(log_output=log_output)
        lines.extend(trend_messages)

        avg_metrics = {
            "avg_speed": avg_speed,
            "avg_acceleration": avg_acceleration,
            "range_of_motion": avg_rom,
            "posture_deviation": avg_posture,
            "smoothness_score": avg_smoothness,
            "fatigue_level": avg_fatigue,
        }

        summary = {
            "video_name": self.video_name,
            "total_reps": self.scount,
            "intervals": intervals,
            "intervals_formatted": formatted_intervals,
            "total_time": total_time,
            "strength_series": strength_series,
            "flagged_feedback": flagged_feedback,
            "all_feedback": list(self.feedback_messages),
            "issues": all_issues,
            "avg_metrics": avg_metrics,
            "avg_engagement": avg_engagement,
            "dominant_muscle": dominant_muscle,
            "session_profile": session_profile,
            "recommendations": recommendations,
            "grade": grade,
            "trend_messages": trend_messages,
            "log": list(lines),
            "saved_set_number": saved_set,
            "recommendation_error": recommendation_error,
        }
        self.session_summary = summary
        return summary

    def save_to_database(self, session_profile: Dict[str, object], recommendations: List[Dict[str, str]]) -> Optional[int]:
        if self.scount == 0:
            return None

        update_database_schema()
        try:
            with sqlite3.connect(DB_PATH) as connection:
                cursor = connection.cursor()

                if Pushup.reset_flag:
                    set_number = 1
                    Pushup.reset_flag = False
                else:
                    set_number = Pushup.set_count or self._next_set_number()

                intervals = [value for value in self.time_diffs if value > 0]
                time_diff_str = ",".join(f"{value:.4f}" for value in intervals) if intervals else "0"
                strength_str = ",".join(f"{value:.4f}" for value in self.strength_indicator) if self.strength_indicator else "0"
                feedback_str = "|".join(self.feedback_messages)
                total_time = session_profile.get("total_time", sum(intervals))

                body_part = session_profile.get("body_part", DEFAULT_BODY_PART)
                goal_tags_str = "|".join(session_profile.get("goal_tags", []))
                issue_flags_str = '; '.join(session_profile.get("issues", []))
                dominant_muscle = session_profile.get("dominant_muscle", "unknown")
                recommended_str = '; '.join(
                    f"{item['exercise']} ({item['reason']})" for item in recommendations
                )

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
                        "pushup",
                        set_number,
                        self.scount,
                        time_diff_str,
                        strength_str,
                        feedback_str,
                        total_time,
                        session_profile.get("avg_speed", self._mean(self.speeds)),
                        session_profile.get("avg_acceleration", self._mean(self.joint_accelerations)),
                        session_profile.get("range_of_motion", self._mean(self.rom_scores)),
                        session_profile.get("posture_deviation", self._mean(self.deviation_scores)),
                        session_profile.get("smoothness_score", self._mean(self.smoothness_scores)),
                        session_profile.get("fatigue_level", self._mean(self.fatigue_levels)),
                        body_part,
                        dominant_muscle,
                        issue_flags_str,
                        goal_tags_str,
                        recommended_str,
                    ),
                )
                connection.commit()
            Pushup.set_count = (set_number or 0) + 1
            print(f"Data saved to set {set_number} in the database.")
            return set_number
        except Exception as exc:
            print(f"Error saving to database: {exc}")
            return None

    @staticmethod
    def recommend_from_history(
        min_sets: int = 5,
        goal: Optional[str] = None,
        mode: str = 'rule',
        model_path: Optional[str] = None,
    ) -> None:
        target_goal = goal or DEFAULT_BODY_PART
        try:
            from src.recommender_factory import get_recommender

            engine = get_recommender(mode, DB_PATH, model_path)
            suggestions = engine.suggest_from_history(goal=target_goal, min_history=min_sets)
        except Exception as exc:
            print(f"\nLong-term recommendation skipped: {exc}")
            return

        if not suggestions:
            print(f"\nNot enough history yet for a long-term recommendation (need {min_sets} sets).")
            return

        print("\nLong-term AI trainer recommendation based on history:")
        for item in suggestions:
            print(f"- {item['exercise']}: {item['reason']}")

    @staticmethod
    def compare_sets(set1: int, set2: int) -> None:
        try:
            with sqlite3.connect(DB_PATH) as connection:
                cursor = connection.cursor()
                cursor.execute("SELECT * FROM ExerciseProgress WHERE set_number = ?", (set1,))
                row1 = cursor.fetchone()
                cursor.execute("SELECT * FROM ExerciseProgress WHERE set_number = ?", (set2,))
                row2 = cursor.fetchone()
        except Exception as exc:
            print(f"Error comparing sets: {exc}")
            return

        if not row1 or not row2:
            print("Error: One or both sets not found in the database.")
            return

        print(f"\nComparison of set {set1} and set {set2}:")
        print(f"Set {set1} total reps: {row1[3]} vs Set {set2} total reps: {row2[3]}")
        print(f"Set {set1} total time: {row1[7]:.2f}s vs Set {set2} total time: {row2[7]:.2f}s")

        def parse_series(series: str) -> list[float]:
            return [float(value) for value in series.split(",") if value.strip()]

        time_diffs1 = parse_series(row1[4])
        time_diffs2 = parse_series(row2[4])
        strength1 = parse_series(row1[5])
        strength2 = parse_series(row2[5])

        Pushup.plot_comparison(time_diffs1, time_diffs2, strength1, strength2, set1, set2)

    @staticmethod
    def plot_comparison(time_diffs1: list[float], time_diffs2: list[float], strength1: list[float], strength2: list[float], set1: int, set2: int) -> None:
        fig, axs = plt.subplots(2, 1, figsize=(10, 10))

        axs[0].plot(time_diffs1, label=f"Set {set1}", marker="o")
        axs[0].plot(time_diffs2, label=f"Set {set2}", marker="o")
        axs[0].set_title("Time differences comparison")
        axs[0].set_xlabel("Rep number")
        axs[0].set_ylabel("Time (s)")
        axs[0].legend()
        axs[0].grid(True)

        axs[1].plot(strength1, label=f"Set {set1}", marker="o")
        axs[1].plot(strength2, label=f"Set {set2}", marker="o")
        axs[1].set_title("Strength indicators comparison")
        axs[1].set_xlabel("Rep number")
        axs[1].set_ylabel("Strength")
        axs[1].legend()
        axs[1].grid(True)

        plt.tight_layout()
        plt.show()

    def plot_analysis(self) -> None:
        intervals = [value for value in self.time_diffs if value > 0]
        if not intervals and not self.strength_indicator:
            print("No data available for plotting.")
            return

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))

        ax1.plot(intervals, marker="o", linestyle="-", color="b")
        ax1.set_xlabel("Rep number")
        ax1.set_ylabel("Time (s) between reps")
        ax1.set_title("Time difference between pushup reps")
        ax1.grid(True)

        ax2.plot(self.strength_indicator, marker="o", linestyle="-", color="r")
        ax2.set_xlabel("Rep number")
        ax2.set_ylabel("Strength indicator")
        ax2.set_title("Strength analysis over reps")
        ax2.grid(True)

        plt.tight_layout()
        plt.show()

    def exercise(
        self,
        source,
        body_part_focus: Optional[str] = None,
        goal_tags: Optional[List[str]] = None,
        display: bool = True,
        show_plots: Optional[bool] = None,
        log_output: bool = True,
        max_duration: Optional[float] = None,
    ) -> Optional[dict[str, object]]:
        if body_part_focus:
            self.set_body_part_focus(body_part_focus)
        if goal_tags is not None:
            self.set_goal_tags(goal_tags)

        self._reset_session_state()
        if max_duration is not None and max_duration <= 0:
            max_duration = None
        if pose is None:
            raise RuntimeError('mediapipe is required for pushup tracking. Install mediapipe (requires Python 3.9-3.12).')

        if isinstance(source, (str, Path)):
            self.video_name = Path(str(source)).name
        else:
            self.video_name = f"source_{source}"

        source_value: Union[str, int] = str(source) if isinstance(source, (str, Path)) else source
        cap = cv2.VideoCapture(source_value)
        if not cap.isOpened():
            if log_output:
                print(f"Error opening video source: {source}")
            return None

        start_wall_time = time.time()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            timestamp = (timestamp_ms / 1000.0) if timestamp_ms and timestamp_ms > 0 else None
            processed_frame = self.process_frame(frame, timestamp=timestamp)

            if display:
                display_frame = processed_frame
                height, width = processed_frame.shape[:2]
                max_width = 1280
                max_height = 720
                scale = min(max_width / width, max_height / height, 1.0)
                if scale < 1.0:
                    new_size = (int(width * scale), int(height * scale))
                    display_frame = cv2.resize(processed_frame, new_size, interpolation=cv2.INTER_AREA)

                cv2.imshow("Pushup Analysis", display_frame)

                if cv2.waitKey(10) & 0xFF == ord("q"):
                    break

            if max_duration is not None:
                if timestamp is not None and timestamp >= max_duration:
                    break
                if timestamp is None and (time.time() - start_wall_time) >= max_duration:
                    break

        cap.release()
        if display:
            cv2.destroyAllWindows()

        plot_flag = display if show_plots is None else show_plots
        summary = self.finish_analysis(show_plots=plot_flag, log_output=log_output)
        return summary

    @staticmethod
    def get_set_info(set_number: int) -> None:
        try:
            with sqlite3.connect(DB_PATH) as connection:
                cursor = connection.cursor()
                cursor.execute("SELECT * FROM ExerciseProgress WHERE set_number = ?", (set_number,))
                row = cursor.fetchone()
        except Exception as exc:
            print(f"Error retrieving data: {exc}")
            return

        if row:
            print(f"\nSet {row[2]} data:")
            print(f"Total reps: {row[3]}")
            print(f"Time diffs (sec): {row[4]}")
            print(f"Strength indicators: {row[5]}")
            print(f"Feedback: {row[6]}")
            print(f"Total time: {row[7]:.2f} seconds")
        else:
            print(f"No data found for set {set_number}.")



















