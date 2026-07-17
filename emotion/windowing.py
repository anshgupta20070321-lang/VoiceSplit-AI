"""
windowing.py

Audio loading, resampling, and fixed-length window splitting.

Updated to use soundfile (fast WAV I/O) + librosa (resampling) instead of
torchaudio, matching the requested transformers/torch/librosa/soundfile
stack. This file isn't SpeechBrain-related, but it's part of the emotion
module's dependency surface, so it's included for consistency -- no other
files needed to change because of this.

Window splitting logic (start/end/hop math) is unchanged from before.
"""

from typing import List, Dict

import numpy as np
import soundfile as sf
import librosa


def load_mono_16k(path: str, target_sr: int = 16000) -> np.ndarray:
    """
    Load a WAV file, downmix to mono, resample to target_sr.
    Returns a 1D float32 numpy array of shape (num_samples,).
    """
    waveform, sr = sf.read(path, dtype="float32", always_2d=False)

    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    if sr != target_sr:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr)

    return waveform.astype(np.float32)


def split_windows(
    waveform: np.ndarray,
    sr: int = 16000,
    window_sec: float = 3.0,
    hop_sec: float = 3.0,
    min_window_sec: float = 1.0,
) -> List[Dict]:
    """
    Split a 1D waveform into fixed-length windows.

    window_sec: length of each analysis window in seconds
    hop_sec:    stride between window starts in seconds (== window_sec for
                non-overlapping windows, < window_sec for overlap)
    min_window_sec: windows shorter than this (e.g. a trailing partial
                window) are dropped, unless the whole clip is shorter than
                min_window_sec, in which case the whole clip is kept.

    Returns a list of dicts: {"start": float_sec, "end": float_sec, "audio": np.ndarray}
    """
    window_len = int(window_sec * sr)
    hop_len = int(hop_sec * sr)
    total_len = len(waveform)

    if total_len == 0:
        return []

    windows = []
    start = 0
    while start < total_len:
        end = min(start + window_len, total_len)
        seg = waveform[start:end]
        seg_duration = (end - start) / sr

        if seg_duration >= min_window_sec or not windows:
            windows.append(
                {
                    "start": round(start / sr, 2),
                    "end": round(end / sr, 2),
                    "audio": seg,
                }
            )
        start += hop_len

    return windows
