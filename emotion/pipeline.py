"""
pipeline.py

Orchestrates emotion recognition over the final separated speaker WAV files
produced by the existing separation pipeline.

Public entry point: analyze_all_speakers(speaker_wav_paths)

No logic changes from the SpeechBrain version -- only the backend import
changed (ser_model.py now wraps a Hugging Face Transformers model instead
of SpeechBrain). Public API, JSON schema, timeline format, confidence
format, and the confidence-weighted dominant-emotion computation are
byte-for-byte identical to before.
"""

import os
import json
import logging
from collections import Counter, defaultdict
from typing import Dict, Optional

from .ser_model import SERModel, SERModelLoadError
from .windowing import load_mono_16k, split_windows

logger = logging.getLogger("emotion_pipeline")
logging.basicConfig(level=logging.INFO)

MAX_BATCH_SIZE = 16  # cap forward-pass batch size to bound peak GPU memory


def _batched(iterable, batch_size):
    for i in range(0, len(iterable), batch_size):
        yield iterable[i : i + batch_size]


def analyze_speaker(
    model: SERModel,
    wav_path: str,
    window_sec: float = 3.0,
    hop_sec: float = 3.0,
) -> Dict:
    """
    Run window-based emotion recognition on a single speaker WAV file.
    Returns {"dominant_emotion": str, "confidence": float, "timeline": [...]}
    """
    waveform = load_mono_16k(wav_path, target_sr=model.SAMPLE_RATE)
    windows = split_windows(waveform, sr=model.SAMPLE_RATE, window_sec=window_sec, hop_sec=hop_sec)

    if not windows:
        return {"dominant_emotion": None, "confidence": 0.0, "timeline": []}

    # Batched inference (chunked to bound memory on long recordings)
    predictions = []
    for chunk in _batched(windows, MAX_BATCH_SIZE):
        segments = [w["audio"] for w in chunk]
        predictions.extend(model.predict_batch(segments))

    timeline = []
    conf_sum_by_emotion = defaultdict(float)
    count_by_emotion = Counter()

    for w, (emotion, confidence) in zip(windows, predictions):
        timeline.append(
            {
                "start": w["start"],
                "end": w["end"],
                "emotion": emotion,
                "confidence": round(confidence, 4),
            }
        )
        conf_sum_by_emotion[emotion] += confidence
        count_by_emotion[emotion] += 1

    # Dominant emotion = highest total confidence mass across windows
    # (robust to one noisy high-confidence outlier window skewing a pure
    # majority vote on short clips).
    dominant_emotion = max(conf_sum_by_emotion, key=lambda e: conf_sum_by_emotion[e])
    dominant_confidence = conf_sum_by_emotion[dominant_emotion] / count_by_emotion[dominant_emotion]

    return {
        "dominant_emotion": dominant_emotion,
        "confidence": round(dominant_confidence, 4),
        "timeline": timeline,
    }


def analyze_all_speakers(
    speaker_wav_paths: Dict[str, str],
    window_sec: float = 3.0,
    hop_sec: float = 3.0,
    device: Optional[str] = None,
) -> Dict:
    """
    Main entry point. Call this right after your separation + enhancement
    stage produces final per-speaker WAV files.

    speaker_wav_paths: e.g. {"speaker_1": "out/speaker_1.wav", "speaker_2": "out/speaker_2.wav"}

    Returns a dict matching the existing JSON schema:
    {
      "speaker_1": {
        "dominant_emotion": "Happy",
        "confidence": 0.93,
        "timeline": [{"start":0,"end":3,"emotion":"Neutral","confidence":0.81}, ...]
      },
      ...
    }
    """
    try:
        model = SERModel.get_instance(device=device)
    except SERModelLoadError as e:
        logger.error(f"[emotion_pipeline] Model failed to load: {e}")
        return {spk: {"error": str(e), "dominant_emotion": None, "confidence": 0.0, "timeline": []}
                for spk in speaker_wav_paths}

    results = {}
    for speaker_id, wav_path in speaker_wav_paths.items():
        try:
            if not os.path.isfile(wav_path):
                raise FileNotFoundError(f"WAV file not found: {wav_path}")
            results[speaker_id] = analyze_speaker(model, wav_path, window_sec, hop_sec)
        except Exception as e:
            logger.warning(f"[emotion_pipeline] Failed on {speaker_id} ({wav_path}): {e}")
            results[speaker_id] = {
                "error": str(e),
                "dominant_emotion": None,
                "confidence": 0.0,
                "timeline": [],
            }

    return results


def print_summary(results: Dict) -> None:
    """Console-friendly per-speaker summary, matching the requested format."""
    for speaker_id, data in results.items():
        print(f"\n{speaker_id.replace('_', ' ').title()}")
        if data.get("error"):
            print(f"  Error: {data['error']}")
            continue
        print(f"Emotion: {data['dominant_emotion']}")
        print(f"Confidence: {data['confidence']}")


def save_json(results: Dict, out_path: str) -> None:
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"[emotion_pipeline] Wrote JSON results to {out_path}")
