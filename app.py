import streamlit as st
import os
import tempfile
import time
from emotion_dashboard import render_emotion_dashboard
from emotion.pipeline import (
    analyze_all_speakers,
    print_summary,
    save_json,
)
# We import the separate_audio function from our modified pipeline script
try:
    from run_pipeline import separate_audio
except ImportError as e:
    st.error(f"Could not import run_pipeline.py: {e}")
    st.stop()

st.set_page_config(page_title="VoiceSplit AI | Speech Separation", page_icon="🎙️", layout="wide")

# ══════════════════════════════════════════════════
# CUSTOM CSS
# ══════════════════════════════════════════════════
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    /* Only style our custom elements globally, let Streamlit handle its own widgets */
    .main .block-container {
        max-width: 1050px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    /* Hide sidebar, header bar, footer, toolbar */
    [data-testid="stSidebar"], [data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"] { 
        display: none !important; 
        visibility: hidden !important;
    }

    /* ── Hero Section ── */
    .hero {
        text-align: center;
        padding: 2.5rem 1rem 1rem 1rem;
    }
    .hero-badge {
        display: inline-block;
        padding: 6px 18px;
        border-radius: 50px;
        background: rgba(99,130,255,0.12);
        border: 1px solid rgba(99,130,255,0.3);
        color: #7c9aff !important;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.8px;
        text-transform: uppercase;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 3rem;
        font-weight: 900;
        line-height: 1.15;
        color: #ffffff !important;
        margin-bottom: 0.8rem;
    }
    .hero-title .grad {
        background: linear-gradient(135deg, #7c9aff 0%, #c084fc 50%, #f472b6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    /* FIX: Center the subtitle */
    .hero-sub {
        font-size: 1.02rem;
        color: #8896b3 !important;
        max-width: 620px;
        margin: 0 auto;
        line-height: 1.7;
        text-align: center !important;
        display: block;
    }

    /* ── Feature Pills ── */
    .pills {
        display: flex;
        justify-content: center;
        gap: 8px;
        flex-wrap: wrap;
        margin: 1.8rem 0 0.5rem 0;
    }
    .pill {
        padding: 6px 13px;
        border-radius: 8px;
        font-size: 0.73rem;
        font-weight: 600;
        border: 1px solid;
    }
    .p-blue   { background: rgba(99,130,255,0.1);  border-color: rgba(99,130,255,0.25); color: #7c9aff !important; }
    .p-purple { background: rgba(168,85,247,0.1);  border-color: rgba(168,85,247,0.25); color: #c084fc !important; }
    .p-cyan   { background: rgba(34,211,238,0.1);  border-color: rgba(34,211,238,0.25); color: #22d3ee !important; }
    .p-green  { background: rgba(52,211,153,0.1);  border-color: rgba(52,211,153,0.25); color: #34d399 !important; }
    .p-pink   { background: rgba(244,114,182,0.1); border-color: rgba(244,114,182,0.25); color: #f472b6 !important; }

    /* ── Divider ── */
    .divider {
        height: 1px;
        background: linear-gradient(90deg, transparent 0%, rgba(99,130,255,0.18) 50%, transparent 100%);
        margin: 1.8rem 0;
        border: none;
    }

    /* ── Section titles ── */
    .section-title {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #7c9aff !important;
        margin-bottom: 0.8rem;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* ── Radio Buttons ── */
    [data-testid="stRadio"] > label > div > p {
        color: #8896b3 !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
    }
    [data-testid="stRadio"] label[data-baseweb="radio"] {
        background: rgba(14,20,35,0.6) !important;
        border: 1px solid rgba(99,130,255,0.12) !important;
        border-radius: 10px !important;
        padding: 11px 16px !important;
        margin-bottom: 6px !important;
    }
    [data-testid="stRadio"] label[data-baseweb="radio"] div p,
    [data-testid="stRadio"] label[data-baseweb="radio"] div span {
        color: #c0c9da !important;
        font-size: 0.88rem !important;
    }

    /* ── Select Box ── */
    [data-testid="stSelectbox"] label p {
        color: #8896b3 !important;
        font-weight: 600 !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        background: rgba(14,20,35,0.6) !important;
        border: 1px solid rgba(99,130,255,0.15) !important;
        border-radius: 10px !important;
        color: #d6dce8 !important;
    }

    /* ── Main Action Button ── */
    .stButton > button[kind="primary"] {
        width: 100% !important;
        background: linear-gradient(135deg, #6382ff 0%, #a855f7 100%) !important;
        color: #ffffff !important;
        border: none !important;
        padding: 14px 28px !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        box-shadow: 0 4px 25px rgba(99,130,255,0.3) !important;
    }

    /* ── Result Metric Cards ── */
    .metric-row { display: flex; gap: 14px; margin: 1rem 0 1.5rem 0; }
    .m-card {
        flex: 1; background: rgba(14,20,35,0.65); border: 1px solid rgba(99,130,255,0.12);
        border-radius: 14px; padding: 20px; text-align: center; position: relative;
    }
    .m-val { font-size: 2rem; font-weight: 800; margin: 0; line-height: 1.2; }
    .m-val.v-blue { color: #7c9aff !important; }
    .m-val.v-green { color: #34d399 !important; }
    .m-val.v-purple { color: #c084fc !important; }
    .m-label { font-size: 0.72rem; color: #5a6785 !important; margin: 4px 0 0 0; font-weight: 600; text-transform: uppercase; }

    /* ── Speaker Cards ── */
    .spk-card {
        background: rgba(14,20,35,0.55); border: 1px solid rgba(99,130,255,0.1);
        border-radius: 14px; padding: 20px 24px; margin-bottom: 14px;
    }
    .spk-head { display: flex; align-items: center; gap: 14px; margin-bottom: 4px; }
    .spk-av {
        width: 42px; height: 42px; border-radius: 12px; display: flex; align-items: center;
        justify-content: center; font-size: 1.15rem; font-weight: 800; color: #ffffff !important; flex-shrink: 0;
    }
    .av1 { background: linear-gradient(135deg, #6382ff, #a855f7); }
    .av2 { background: linear-gradient(135deg, #22d3ee, #34d399); }
    .av3 { background: linear-gradient(135deg, #f472b6, #fb923c); }
    .av4 { background: linear-gradient(135deg, #a855f7, #f472b6); }
    .av5 { background: linear-gradient(135deg, #34d399, #6382ff); }
    .spk-name { font-size: 1rem; font-weight: 700; color: #e0e6f0 !important; margin: 0; }
    
    .audio-tag { font-size: 0.74rem; font-weight: 600; text-transform: uppercase; margin-bottom: 6px; }
    .audio-tag.raw { color: #7c9aff !important; }
    .audio-tag.enh { color: #34d399 !important; }

    .nospeech {
        background: rgba(251,146,60,0.07); border: 1px solid rgba(251,146,60,0.25);
        border-radius: 14px; padding: 2.5rem; text-align: center;
    }
    .nospeech h3 { color: #fb923c !important; }
    
    .success-hdr { text-align: center; padding: 0.5rem 0 0.8rem 0; }
    .success-hdr h2 { font-size: 1.6rem; font-weight: 800; color: #ffffff !important; margin: 0; }
    .success-hdr h2 .grad { background: linear-gradient(135deg, #34d399, #22d3ee); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }

    audio { width: 100% !important; border-radius: 8px !important; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════
# HERO
# ══════════════════════════════════════════════════
st.markdown("""
<div class="hero">
    <div class="hero-badge">AI-Powered Audio Intelligence</div>
    <div class="hero-title"><span class="grad">VoiceSplit</span> AI</div>
    <div class="hero-sub">
        Upload a noisy audio file with overlapping speakers. Our multi-decoder DPRNN pipeline
        isolates each voice, removes background noise, and delivers enhanced 48 kHz audio.
    </div>
    <div class="pills">
        <span class="pill p-blue">Multi-Decoder DPRNN</span>
        <span class="pill p-purple">Fine-Tuned Classifier</span>
        <span class="pill p-cyan">MossFormer2 Enhancement</span>
        <span class="pill p-green">VAD-Gated Front-End</span>
        <span class="pill p-pink">Blind Quality Estimation</span>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════
# INPUT SECTION
# ══════════════════════════════════════════════════
col_upload, col_config = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown('<div class="section-title"><span class="icon">&#127925;</span> Upload Audio File</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Drag and drop your .wav file here", type=["wav"], label_visibility="collapsed")

with col_config:
    st.markdown('<div class="section-title"><span class="icon">&#9881;&#65039;</span> Speaker Configuration</div>', unsafe_allow_html=True)
    knows_speakers = st.radio(
        "How should we detect speakers?",
        ("Automatic Detection (Unknown Speakers)", "Manual Selection (Bypass Classifier)")
    )
    num_speakers = None
    if knows_speakers.startswith("Manual"):
        num_speakers = st.selectbox("Number of Speakers", [2, 3, 4, 5])
        st.info("Classifier head bypassed -- the pipeline will directly use the decoder head for this speaker count.")
    else:
        st.info("The fine-tuned classifier head will automatically predict the number of speakers (2-5).")

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════
# PROCESS BUTTON
# ══════════════════════════════════════════════════
if st.button("Separate & Enhance Audio", type="primary"):
    if uploaded_file is None:
        st.warning("Please upload a .wav file first.")
    else:
        status_box = st.empty()
        status_box.info("Processing your audio... Running VAD gate, Multi-Decoder DPRNN separation, and MossFormer2 enhancement. This may take a few minutes.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = tmp.name

        try:
            results = separate_audio(tmp_path, num_speakers=num_speakers)
            status_box.empty()

            emotion_results = None

    # ----------------------------------------------------
    # Run emotion recognition after separation succeeds
    # ----------------------------------------------------
            if results and results.get("status") == "success":

                speaker_paths = {}

                for track in results["tracks"]:
            # Prefer enhanced audio if available
                    if track["enh_path"] and os.path.exists(track["enh_path"]):
                        speaker_paths[f"Speaker {track['speaker_idx']}"] = track["enh_path"]
                    else:
                        speaker_paths[f"Speaker {track['speaker_idx']}"] = track["raw_path"]

                emotion_results = analyze_all_speakers(
            speaker_paths,
            window_sec=3.0,
            hop_sec=3.0,
                )

    # ----------------------------------------------------
    # No speech
    # ----------------------------------------------------
            if results is None or results.get("status") == "no_speech":
                msg = results.get("message", "No speech detected.") if results else "No speech detected."

                st.markdown(f"""
                <div class="nospeech">
                    <div class="ns-icon">&#128263;</div>
                    <h3>No Speech Detected</h3>
                    <p>{msg} Please try a different audio file.</p>
                </div>
                """, unsafe_allow_html=True)

    # ----------------------------------------------------
    # Success
    # ----------------------------------------------------
            elif results.get("status") == "success":

                n = results["num_speakers_detected"]

                st.markdown(f"""
            <div class="success-hdr">
            <h2><span class="grad">Separation Complete</span></h2>
            <p>Successfully isolated <strong>{n}</strong> speaker{'s' if n > 1 else ''} from your audio</p>
            </div>
            """, unsafe_allow_html=True)

            dist = results.get("distinctness_pct")
            sisdr = results.get("avg_sisdr_db")

            cards = f'<div class="metric-row"><div class="m-card mc-blue"><p class="m-val v-blue">{n}</p><p class="m-label">Speakers Detected</p></div>'

            if dist is not None:
                cards += f'<div class="m-card mc-green"><p class="m-val v-green">{dist:.0f}%</p><p class="m-label">Track Distinctness</p></div>'

            if sisdr is not None:
                cards += f'<div class="m-card mc-purple"><p class="m-val v-purple">{sisdr:.1f} dB</p><p class="m-label">Avg Pairwise SI-SDR</p></div>'

            cards += '</div>'
            st.markdown(cards, unsafe_allow_html=True)

            av_cls = ["av1", "av2", "av3", "av4", "av5"]

            for track in results["tracks"]:

                idx = track["speaker_idx"]
                ac = av_cls[(idx - 1) % 5]

                st.markdown(f"""
                <div class="spk-card">
                    <div class="spk-head">
                        <div class="spk-av {ac}">{idx}</div>
                        <div>
                            <p class="spk-name">Speaker {idx}</p>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                a1, a2 = st.columns(2)

                with a1:
                    st.markdown(
                    '<div class="audio-tag raw">Raw Separation (8 kHz)</div>',
                    unsafe_allow_html=True,
                    )
                    if os.path.exists(track["raw_path"]):
                        st.audio(track["raw_path"])

                with a2:
                    st.markdown(
                    '<div class="audio-tag enh">Enhanced (48 kHz)</div>',
                    unsafe_allow_html=True,
                    )
                    if track["enh_path"] and os.path.exists(track["enh_path"]):
                        st.audio(track["enh_path"])

        # ----------------------------------------------------
        # Emotion Dashboard (ONLY ONCE)
        # ----------------------------------------------------
            if emotion_results:
                st.markdown("---")
                render_emotion_dashboard(emotion_results)

        except Exception as e:
            status_box.empty()
            st.error(f"Processing error: {e}")

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)