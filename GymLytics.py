import argparse
from typing import List, Optional
import sqlite3
import os

from src.exercies.Pushup import Pushup, update_database_schema
from src.exercies.Plank import Plank
from src.exercies.Squat import Squat
from src.exercies.ShoulderTap import ShoulderTap
from src.exercies.Lunges import Lunges
from src.recommender_factory import get_recommender
from src.recommendation import DEFAULT_BODY_PART

DB_NAME = os.path.abspath("exercise_progress.db")


def initialize_database() -> None:
    connection = sqlite3.connect(DB_NAME)
    cursor = connection.cursor()
    cursor.execute(
        '''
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
        '''
    )
    connection.commit()
    connection.close()
    update_database_schema()
    print(f"Database initialized at {DB_NAME}")


initialize_database()


class GymLytics:
    def __init__(
        self,
        body_part_focus: Optional[str] = None,
        goal_tags: Optional[List[str]] = None,
        recommender_mode: str = 'rule',
        learned_model_path: Optional[str] = None,
    ) -> None:
        self.session_body_part = body_part_focus
        self.goal_tags = goal_tags or []
        self.recommender_mode = recommender_mode or 'rule'
        self.learned_model_path = learned_model_path

        self.pushup = Pushup()
        self.pushup.set_recommender_mode(self.recommender_mode, self.learned_model_path)
        if self.session_body_part:
            self.pushup.set_body_part_focus(self.session_body_part)
        if self.goal_tags:
            self.pushup.set_goal_tags(self.goal_tags)

        self.plank = Plank()
        self.squat = Squat()
        self.shoulderTap = ShoulderTap()
        self.lunges = Lunges()

    def rep(
        self,
        exercise_type: str,
        source,
        body_part_focus: Optional[str] = None,
        goal_tags: Optional[List[str]] = None,
    ) -> None:
        exercise_key = exercise_type.lower()
        if exercise_key == "pushup":
            target_body_part = body_part_focus or self.session_body_part
            target_goal_tags = goal_tags if goal_tags is not None else self.goal_tags
            self.pushup.exercise(
                source,
                body_part_focus=target_body_part,
                goal_tags=target_goal_tags,
            )
        elif exercise_key == "plank":
            self.plank.exercise(source)
        elif exercise_key == "squat":
            self.squat.exercise(source)
        elif exercise_key == "shouldertap":
            self.shoulderTap.exercise(source)
        elif exercise_key == "lunges":
            self.lunges.exercise(source)
        else:
            raise ValueError(f"Invalid exercise type: {exercise_type}")

    @staticmethod
    def show_recommendations(
        goal: Optional[str],
        top_n: int = 3,
        min_history: int = 5,
        mode: str = 'rule',
        model_path: Optional[str] = None,
    ) -> None:
        engine = get_recommender(mode, DB_NAME, model_path)
        suggestions = engine.suggest_from_history(goal=goal, min_history=min_history, top_n=top_n)
        if not suggestions:
            target = goal or 'the selected body part'
            print(f"\nNo recommendations available yet for {target}. Add more tracked sets.")
            return
        print("\nRecommended next exercises:")
        for item in suggestions:
            print(f"- {item['exercise']}: {item['reason']}")

    @staticmethod
    def query_set(set_number: int) -> None:
        try:
            connection = sqlite3.connect(DB_NAME)
            cursor = connection.cursor()
            cursor.execute("SELECT * FROM ExerciseProgress WHERE set_number = ?", (set_number,))
            row = cursor.fetchone()
            connection.close()

            if row:
                print(f"\nSet {row[2]} Data:")
                print(f"Total Reps: {row[3]}")
                print(f"Time Diffs (sec): {row[4]}")
                print(f"Strength Indicators: {row[5]}")
                print(f"Feedback: {row[6]}")
                print(f"Total Time: {row[7]:.2f} seconds")
            else:
                print(f"No data found for Set {set_number}.")
        except Exception as e:
            print(f"Error retrieving data: {e}")

    @staticmethod
    def compare_sets(set1: int, set2: int) -> None:
        try:
            connection = sqlite3.connect(DB_NAME)
            cursor = connection.cursor()
            cursor.execute("SELECT * FROM ExerciseProgress WHERE set_number = ?", (set1,))
            data1 = cursor.fetchone()
            cursor.execute("SELECT * FROM ExerciseProgress WHERE set_number = ?", (set2,))
            data2 = cursor.fetchone()
            connection.close()

            if not data1 or not data2:
                print("One or both sets not found in the database.")
                return

            print(f"\nComparison of Set {set1} and Set {set2}:")
            print(f"Total Reps: {data1[3]} vs {data2[3]}")
            print(f"Total Time: {data1[7]:.2f} sec vs {data2[7]:.2f} sec")

            time_diffs1 = list(map(float, data1[4].split(',')))
            time_diffs2 = list(map(float, data2[4].split(',')))
            strength1 = list(map(float, data1[5].split(',')))
            strength2 = list(map(float, data2[5].split(',')))

            print("\nTime Differences Analysis:")
            for i, (t1, t2) in enumerate(zip(time_diffs1, time_diffs2), 1):
                trend = "increased" if t2 < t1 else "decreased"
                print(f"Rep {i}: {t1:.2f} sec vs {t2:.2f} sec ({trend})")

            print("\nStrength Indicator Analysis:")
            for i, (s1, s2) in enumerate(zip(strength1, strength2), 1):
                trend = "increased" if s2 > s1 else "decreased"
                print(f"Rep {i}: {s1:.2f} vs {s2:.2f} ({trend})")

            Pushup.plot_comparison(time_diffs1, time_diffs2, strength1, strength2, set1, set2)

        except Exception as e:
            print(f"Error comparing sets: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-type', "--type", help="Type of exercise", type=str)
    parser.add_argument('-source', "--source", help="Path to video source or webcam index", type=str)
    parser.add_argument('-set', "--set", help="Specify a set number to retrieve data", type=int)
    parser.add_argument('-compare', "--compare", nargs=2, metavar=("SET1", "SET2"), help="Compare two sets", type=int)
    parser.add_argument('--body-part', dest='body_part', help='Target body part for this session (e.g., chest, back).')
    parser.add_argument('--goal-tag', dest='goal_tags', action='append', help='Optional goal tags (e.g., strength, endurance). Repeat to add multiple tags.')
    parser.add_argument('--recommend', dest='recommend', help='Show AI recommendations for the specified body part.')
    parser.add_argument('--top', dest='top', type=int, default=3, help='Number of recommendations to display.')
    parser.add_argument('--min-history', dest='min_history', type=int, default=5, help='Minimum sets required before recommendations are shown.')
    parser.add_argument('--recommender', dest='recommender', choices=['rule', 'learned'], default='rule', help='Choose which recommender to use (default: rule).')
    parser.add_argument('--learned-model', dest='learned_model', help='Path to a trained learned recommender model.')
    parser.add_argument('-reset', "--reset", help='Reset set count to start from Set 1', action='store_true')
    args = parser.parse_args()

    if args.recommend:
        target = args.recommend or args.body_part or DEFAULT_BODY_PART
        GymLytics.show_recommendations(
            target,
            top_n=args.top,
            min_history=args.min_history,
            mode=args.recommender,
            model_path=args.learned_model,
        )
    elif args.reset:
        Pushup.reset_set_count()
    elif args.compare:
        GymLytics.compare_sets(args.compare[0], args.compare[1])
    elif args.set:
        Pushup.get_set_info(args.set)
    else:
        if not args.type or not args.source:
            print("You must specify both -type and -source arguments to perform an exercise.")
        else:
            Pushup.initialize_set_count()
            source = int(args.source) if args.source.isdigit() else args.source
            gym = GymLytics(
                body_part_focus=args.body_part,
                goal_tags=args.goal_tags,
                recommender_mode=args.recommender,
                learned_model_path=args.learned_model,
            )
            gym.rep(
                args.type,
                source,
                body_part_focus=args.body_part,
                goal_tags=args.goal_tags,
            )
