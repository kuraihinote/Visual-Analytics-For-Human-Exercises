from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import pandas as pd
import streamlit as st

from src.exercies.Pushup import Pushup
from src.exercies.Squat import Squat
from src.recommendation import BODY_PART_ALIASES, DEFAULT_BODY_PART

VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv")
DEFAULT_VIDEO_ROOTS = [Path("src/videos"), Path("src/videos/skipped")]
DEFAULT_GOAL_TAGS = ["strength", "endurance", "hypertrophy", "mobility", "recovery"]
REPORT_PATH = Path("training/models/recommender_report.txt")

st.set_page_config(page_title="GymLytics Analyzer", layout="wide")


@st.cache_data(show_spinner=False)
def discover_videos(extra_dirs: Tuple[str, ...]) -> List[Tuple[str, str]]:
    """Return display name and absolute path pairs for available videos."""
    roots = list(DEFAULT_VIDEO_ROOTS)
    for raw in extra_dirs:
        if not raw:
            continue
        roots.append(Path(raw).expanduser())

    choices: list[tuple[str, str]] = []
    seen: set[Path] = set()
    cwd = Path.cwd()
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                display = str(resolved.relative_to(cwd))
            except ValueError:
                display = str(resolved)
            choices.append((display, str(resolved)))
    return choices


@st.cache_data(show_spinner=False)
def load_report(path_str: str) -> str:
    report_path = Path(path_str)
    if report_path.exists():
        try:
            return report_path.read_text(encoding="utf-8")
        except Exception:
            return report_path.read_text(errors="ignore")
    return ""


def normalise_goal_tags(selected: List[str], custom_text: str) -> List[str]:
    values: list[str] = []
    for tag in selected:
        cleaned = tag.strip().lower()
        if cleaned:
            values.append(cleaned)
    if custom_text:
        for raw in custom_text.split(","):
            cleaned = raw.strip().lower()
            if cleaned:
                values.append(cleaned)
    # Preserve order while removing duplicates.
    return list(dict.fromkeys(values))


def run_analysis(
    exercise_type: str,
    source: Union[Path, str, int],
    body_part: Optional[str],
    goal_tags: List[str],
    recommender_mode: str,
    learned_model_path: Optional[str],
    *,
    display_overlay: bool,
    max_duration: Optional[float],
) -> Optional[dict[str, object]]:
    if exercise_type == "pushup":
        model = Pushup()
        model.set_recommender_mode(recommender_mode, learned_model_path)
    elif exercise_type == "squat":
        model = Squat()
        model.body_part_focus = "legs"
    else:
        st.error(f"Unsupported exercise type: {exercise_type}")
        return None

    if isinstance(source, Path):
        source_value: Union[str, int] = str(source)
    else:
        source_value = source
    kwargs = dict(
        body_part_focus=body_part,
        goal_tags=goal_tags or None,
        display=display_overlay,
        log_output=False,
        max_duration=max_duration,
    )
    if exercise_type == "pushup":
        kwargs["show_plots"] = False

    try:
        summary = model.exercise(source_value, **kwargs)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Analysis failed: {exc}")
        return None
    return summary


st.title("GymLytics Analyzer")
st.caption("Select a recorded session, run the analysis, and explore metrics, trends, and AI suggestions.")

selected_video: Optional[Path] = None
analysis_source: Union[Path, int, None] = None
max_duration: Optional[float] = None
show_preview = False

with st.sidebar:
    st.header("Session Options")
    exercise_type = st.selectbox("Exercise type", ["pushup", "squat"], index=0)
    source_mode = st.radio("Input source", ["Video file", "Live webcam"], index=0)

    if source_mode == "Video file":
        extra_dir = st.text_input("Additional video folder", value="", placeholder="Optional absolute or relative path")
        video_choices = discover_videos((extra_dir.strip(),))
        if video_choices:
            selected_choice = st.selectbox(
                "Video file",
                video_choices,
                format_func=lambda item: item[0],
            )
            selected_video = Path(selected_choice[1])
            analysis_source = selected_video
            show_preview = st.checkbox("Preview video", value=False)
        else:
            st.warning("No video files found. Add recordings to src/videos or provide a folder above.")
    else:
        st.info("Recording uses your webcam. Capture stops automatically after the duration you choose.")
        webcam_index = int(st.number_input("Webcam index", value=0, step=1, format="%d"))
        capture_seconds = st.slider("Capture duration (seconds)", min_value=3, max_value=60, value=10, step=1)
        analysis_source = webcam_index
        max_duration = float(capture_seconds)

    body_part_options = sorted({DEFAULT_BODY_PART, *BODY_PART_ALIASES.values(), "legs"})
    default_body = "legs" if exercise_type == "squat" else DEFAULT_BODY_PART
    body_part = st.selectbox("Body part focus", body_part_options, index=body_part_options.index(default_body))

    goal_tags = st.multiselect("Goal tags", DEFAULT_GOAL_TAGS, default=[])
    custom_goals = st.text_input("Custom goal tags", placeholder="Comma separated")
    goal_tags = normalise_goal_tags(goal_tags, custom_goals)

    recommender_mode = st.selectbox("Recommender", ["rule", "learned"], index=0)
    learned_model_path: Optional[str] = None
    if recommender_mode == "learned":
        default_model = Path("training/models/recommender.joblib")
        learned_model_path = st.text_input(
            "Learned model path",
            value=str(default_model) if default_model.exists() else "",
            placeholder="Path to joblib file",
        ) or None

    display_overlay = st.checkbox(
        "Show OpenCV window during capture (press 'q' to stop early)",
        value=False,
        help="Opens a desktop window with annotations. Leave unchecked for headless capture.",
    )
    show_log = st.checkbox("Show detailed log", value=True)

if "analysis_summary" not in st.session_state:
    st.session_state.analysis_summary = None
if "analysis_error" not in st.session_state:
    st.session_state.analysis_error = None
if "last_analysis_key" not in st.session_state:
    st.session_state.last_analysis_key = None

# Clear stale results when the input selection changes (e.g., switching exercise or video).
current_key = (
    exercise_type,
    str(analysis_source),
    tuple(goal_tags),
    body_part,
    recommender_mode,
    learned_model_path,
)
if st.session_state.last_analysis_key != current_key:
    st.session_state.analysis_summary = None
    st.session_state.analysis_error = None
    st.session_state.last_analysis_key = current_key

start_analysis = st.button("Run analysis", type="primary", disabled=analysis_source is None)
if start_analysis and analysis_source is not None:
    st.session_state.analysis_error = None
    with st.spinner(f"Analyzing {exercise_type} session..."):
        summary = run_analysis(
            exercise_type,
            analysis_source,
            body_part,
            goal_tags,
            recommender_mode,
            learned_model_path,
            display_overlay=display_overlay,
            max_duration=max_duration,
        )
    if summary is None:
        st.session_state.analysis_summary = None
        st.session_state.analysis_error = "Analysis did not complete. Check the console for details."
    else:
        st.session_state.analysis_summary = summary

summary = st.session_state.analysis_summary
if st.session_state.analysis_error:
    st.error(st.session_state.analysis_error)

if selected_video is not None and show_preview:
    st.subheader("Video preview")
    st.video(str(selected_video))

if summary:
    st.subheader("Session overview")
    st.caption(f"Source: {summary.get('video_name', 'unknown')}")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total reps", summary.get("total_reps", 0))
    total_time = summary.get("total_time", 0.0)
    col2.metric("Total time (s)", f"{total_time:.2f}")
    col3.metric("Grade", summary.get("grade") or "-")
    col4.metric("Dominant muscle", summary.get("dominant_muscle", "unknown").capitalize())

    metrics = summary.get("avg_metrics", {})
    if metrics:
        st.subheader("Performance metrics")
        metrics_df = pd.DataFrame([metrics]).rename(columns={
            "avg_speed": "Avg speed (reps/s)",
            "avg_acceleration": "Avg acceleration",
            "range_of_motion": "Range of motion",
            "posture_deviation": "Posture deviation",
            "smoothness_score": "Smoothness score",
            "fatigue_level": "Fatigue level",
        })
        st.dataframe(metrics_df, use_container_width=True)

    intervals = summary.get("intervals") or []
    if intervals:
        st.subheader("Tempo insights")
        intervals_df = pd.DataFrame({"rep": range(1, len(intervals) + 1), "seconds": intervals})
        st.line_chart(intervals_df.set_index("rep"))

    strength_series = summary.get("strength_series") or []
    if strength_series:
        strength_df = pd.DataFrame(strength_series)
        st.line_chart(strength_df.set_index("rep")[["strength"]])

    engagement = summary.get("avg_engagement") or {}
    if engagement:
        st.subheader("Average muscle engagement")
        engagement_df = pd.DataFrame.from_dict(engagement, orient="index", columns=["activation"])
        st.bar_chart(engagement_df)

    issues = summary.get("issues") or []
    if issues:
        st.subheader("Key focus areas")
        for item in issues:
            st.warning(item)
    else:
        st.subheader("Key focus areas")
        st.success("No major issues detected in this session.")

    flagged = summary.get("flagged_feedback") or []
    if flagged:
        st.subheader("Form alerts")
        for item in flagged:
            st.info(item)

    recommendations = summary.get("recommendations") or []
    st.subheader("AI recommendations")
    if recommendations:
        for item in recommendations:
            st.write(f"- **{item['exercise']}** - {item['reason']}")
    else:
        st.write("No follow-up recommendations were generated for this session.")
    if summary.get("recommendation_error"):
        st.warning(f"Recommender note: {summary['recommendation_error']}")

    trend_messages = summary.get("trend_messages") or []
    st.subheader("Progress trends")
    if trend_messages:
        for line in trend_messages:
            st.write(line)
    else:
        st.write("Trend analysis is available after at least four recorded sessions.")

    if show_log:
        log_messages = summary.get("log") or []
        with st.expander("Detailed analysis log", expanded=False):
            st.text("\n".join(log_messages))
else:
    st.info("Run an analysis to view session metrics and recommendations.")

st.subheader("Recommender evaluation report")
report_text = load_report(str(REPORT_PATH))
if report_text:
    with st.expander("View report", expanded=False):
        st.text(report_text)
else:
    st.write("No evaluation report found at training/models/recommender_report.txt.")






