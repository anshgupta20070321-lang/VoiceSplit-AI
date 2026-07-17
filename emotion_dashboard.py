"""
emotion_dashboard.py

Frontend-only rendering module for emotion recognition results.
Consumes the existing `emotion_results` dict produced by
`emotion.analyze_all_speakers()` exactly as-is -- no backend changes,
no change to the JSON schema, no change to analyze_all_speakers().

Public entry point: render_emotion_dashboard(emotion_results)

Usage in your Streamlit app:

    from emotion_dashboard import render_emotion_dashboard

    emotion_results = analyze_all_speakers(speaker_paths)
    # st.json(emotion_results)   <-- REMOVE this line
    render_emotion_dashboard(emotion_results)   # ADD this line instead
"""

from collections import Counter
from typing import Dict

import pandas as pd
import streamlit as st

EMOTION_COLORS = {
    "Happy": "#16a34a",    # green
    "Neutral": "#2563eb",  # blue
    "Sad": "#7c3aed",      # purple
    "Angry": "#dc2626",    # red
}

EMOTION_EMOJI = {
    "Happy": "😄",
    "Neutral": "😐",
    "Sad": "😢",
    "Angry": "😠",
}

# Fixed display order so the distribution section is consistent across speakers
EMOTION_ORDER = ["Happy", "Neutral", "Sad", "Angry"]

DEFAULT_COLOR = "#64748b"  # slate, for any unmapped/unexpected label
DEFAULT_EMOJI = "❓"


def _badge_html(emotion: str) -> str:
    color = EMOTION_COLORS.get(emotion, DEFAULT_COLOR)
    return (
        f'<span style="background-color:{color}1a; color:{color}; '
        f'padding:4px 14px; border-radius:999px; font-weight:600; '
        f'font-size:0.95rem; display:inline-block;">{emotion}</span>'
    )


def _render_dominant_emotion(data: Dict) -> None:
    emotion = data.get("dominant_emotion")
    confidence = data.get("confidence", 0.0)
    emoji = EMOTION_EMOJI.get(emotion, DEFAULT_EMOJI)

    col_emoji, col_label, col_conf = st.columns([1, 2, 2])

    with col_emoji:
        st.markdown(
            f'<div style="font-size:56px; text-align:center; line-height:1.2;">{emoji}</div>',
            unsafe_allow_html=True,
        )

    with col_label:
        st.caption("Dominant Emotion")
        st.markdown(_badge_html(emotion) if emotion else "—", unsafe_allow_html=True)

    with col_conf:
        st.metric(label="Confidence", value=f"{confidence * 100:.1f}%")


def _render_timeline_table(timeline: list) -> None:
    st.markdown("**Emotion Timeline**")
    if not timeline:
        st.caption("No timeline data available.")
        return

    rows = [
        {
            "Time": f"{w['start']:.1f}s – {w['end']:.1f}s",
            "Emotion": w["emotion"],
            "Confidence": f"{w['confidence'] * 100:.1f}%",
        }
        for w in timeline
    ]
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)


def _render_distribution(timeline: list) -> None:
    st.markdown("**Emotion Distribution**")
    if not timeline:
        st.caption("No distribution data available.")
        return

    counts = Counter(w["emotion"] for w in timeline)
    total = sum(counts.values())

    # Show every canonical emotion (even 0%) for a consistent layout,
    # plus any unexpected labels the model might have returned.
    labels_to_show = list(EMOTION_ORDER)
    for label in counts:
        if label not in labels_to_show:
            labels_to_show.append(label)

    for emotion in labels_to_show:
        pct = counts.get(emotion, 0) / total if total else 0.0
        col_label, col_bar, col_pct = st.columns([1.3, 5, 1])

        with col_label:
            st.markdown(_badge_html(emotion), unsafe_allow_html=True)
        with col_bar:
            st.progress(pct)
        with col_pct:
            st.write(f"{pct * 100:.1f}%")


def render_emotion_dashboard(emotion_results: Dict) -> None:
    """
    Renders a full emotion dashboard for every speaker in emotion_results.
    Replaces raw st.json(emotion_results) output entirely.
    """
    if not emotion_results:
        st.info("No emotion recognition results available.")
        return

    st.subheader("🎙️ Speaker Emotion Analysis")

    for speaker_id, data in emotion_results.items():
        speaker_label = speaker_id.replace("_", " ").title()

        with st.container(border=True):
            st.markdown(f"#### {speaker_label}")

            if data.get("error"):
                st.error(f"Emotion analysis failed for this speaker: {data['error']}")
                continue

            _render_dominant_emotion(data)
            st.divider()
            _render_timeline_table(data.get("timeline", []))
            st.divider()
            _render_distribution(data.get("timeline", []))

        st.write("")  # spacing between speaker cards