# — Fix Windows cp1252 encoding before ANY print() with emoji —
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ==========================================
# LOCAL (VS CODE) VERSION -- reviewed against the source-verified pipeline design.
#
# BEFORE RUNNING: fix your pip install list first --
#   pip install "numpy==1.26.4" "scipy==1.13.1"
# torch==2.2.2 is NOT compatible with numpy>=2.0 (confirmed: tensor.numpy() raises
# "RuntimeError: Numpy is not available" on torch<2.3 with numpy 2.x), and this pipeline
# calls .numpy() constantly. Everything else in your install list is fine as-is.
#
# Fixes applied vs. the previous local draft, and why:
#   1. ClearVoice CPU-forcing actually works now. Setting a "cpu" device variable does
#      nothing -- ClearVoice's own SpeechModel.__init__ (clearvoice/networks.py) calls
#      torch.cuda.is_available() itself and auto-grabs whatever GPU it finds, ignoring any
#      variable in this script (confirmed by reading the source directly). The real fix is
#      the _force_clearvoice_cpu() context manager below.
#   2. Removed the global torch.load(weights_only=False) monkeypatch: it's a security
#      regression, AND a complete no-op on torch==2.2.2 (that version already defaults to
#      weights_only=False; the patch only matters on torch>=2.6). Your two checkpoint loads
#      now pass weights_only=True explicitly instead -- safe for plain state_dicts.
#   3. Removed the "uncertainty-aware ensemble" / energy-based pruning block. It duplicates
#      Novelty 1's job with a cruder, less reliable signal (summed amplitude vs. actual VAD
#      speech-presence), and wasn't part of the reviewed design. Ask if you want a proper
#      version of that idea built on top of Novelty 1 instead.
#   4. Re-added PYTORCH_CUDA_ALLOC_CONF -- helps most exactly in a low-VRAM situation like a
#      2-4GB MX250, so worth keeping even though its effect on Windows isn't guaranteed.
#   5. All paths (custom_model.py, checkpoints, input file, output folder) now resolve
#      relative to this script's own location, not the current working directory.
#   6. Missing fine-tuned checkpoint files now print an explicit warning instead of silently
#      falling back to the un-fine-tuned base model with zero indication.
# ==========================================

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import sys
import gc
import warnings
import urllib.request
import contextlib
warnings.filterwarnings("ignore")

import torch
import torch.nn.functional as F
import numpy as np
import soundfile as sf
import librosa

# ==========================================
# Paths -- resolved relative to this script's own folder, not the current working directory.
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PY_URL = "https://raw.githubusercontent.com/asteroid-team/asteroid/master/egs/wsj0-mix-var/Multi-Decoder-DPRNN/model.py"
MODEL_PY_PATH = os.path.join(SCRIPT_DIR, "custom_model.py")
if not os.path.exists(MODEL_PY_PATH):
    print("Downloading custom_model.py...")
    urllib.request.urlretrieve(MODEL_PY_URL, MODEL_PY_PATH)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from asteroid.models import BaseModel
from asteroid.losses import PITLossWrapper, pairwise_neg_sisdr
from custom_model import MultiDecoderDPRNN

# ==========================================
# 1b. DEVICE PLACEMENT (GPU for DPRNN, CPU for ClearVoice)
# ==========================================
if torch.cuda.is_available():
    device = torch.device("cuda:0")
    print(f"✅ Using {torch.cuda.get_device_name(0)} for DPRNN separation")
else:
    device = torch.device("cpu")
    print("⚠️ No CUDA GPU found, using CPU for DPRNN")

vad_device = torch.device("cpu")
enhance_device = torch.device("cpu")   # informational only -- see _force_clearvoice_cpu()

def free_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

@contextlib.contextmanager
def _force_clearvoice_cpu():
    """
    CONFIRMED by reading clearvoice/networks.py directly: SpeechModel.__init__ calls
    torch.cuda.is_available() itself and, if True, auto-grabs a GPU via nvidia-smi -- it does
    not look at any device variable set in this script. On a 2-4GB MX250 already running the
    DPRNN model, also loading ClearVoice's two 48kHz models (SE + SR) onto the same GPU is a
    near-guaranteed CUDA OOM. This context manager makes torch.cuda.is_available() temporarily
    report False (only for the duration of the `with` block, only affecting ClearVoice's own
    construction call), forcing its device logic down the CPU branch, then restores the real
    function afterward. ClearVoice's checkpoint loading already uses a device-agnostic
    map_location, so this doesn't break anything else.
    """
    original_is_available = torch.cuda.is_available
    try:
        torch.cuda.is_available = lambda: False
        yield
    finally:
        torch.cuda.is_available = original_is_available

# ==========================================
# 2. LOAD VAD MODEL & DPRNN MODEL
# ==========================================
TARGET_SR = 8000
ENHANCE_SR = 48000
ENHANCE_WITH_CLEARVOICE = True
BLIND_QUALITY_PRUNING = True

DUPLICATE_TRACK_SISDR_THRESHOLD_DB = 10.0
CONFIDENCE_SISDR_FLOOR_DB = 0.0
CONFIDENCE_SISDR_CEIL_DB = 15.0

MODEL_NAME = "JunzheJosephZhu/MultiDecoderDPRNN"

print("Loading Silero VAD on CPU...")
vad_model, vad_utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad', force_reload=False)
vad_model.to(vad_device)
vad_model.eval()
(get_speech_timestamps, save_audio, read_audio, VADIterator, collect_chunks) = vad_utils
print("✅ Silero VAD loaded!")

SELECTOR_PATH = os.path.join(SCRIPT_DIR, "fine_tuned_selector_v2.pth")
SEPARATORS_PATH = os.path.join(SCRIPT_DIR, "fine_tuned_separators_v2.pth")
# Double-check these filenames match exactly what you placed next to this script -- a mismatch
# is silent otherwise (see FIX #6 above).

print(f"Loading base DPRNN on {device}...")
model = MultiDecoderDPRNN.from_pretrained(MODEL_NAME)

if os.path.exists(SELECTOR_PATH):
    model.decoder_select.selector.load_state_dict(torch.load(SELECTOR_PATH, map_location=device, weights_only=True))
    print("✅ Fine-tuned classification head loaded!")
else:
    print(f"⚠️ {SELECTOR_PATH} not found — using the BASE (non-fine-tuned) classification head.")
if os.path.exists(SEPARATORS_PATH):
    model.decoder_select.decoders.load_state_dict(torch.load(SEPARATORS_PATH, map_location=device, weights_only=True))
    print("✅ Fine-tuned separator heads loaded!")
else:
    print(f"⚠️ {SEPARATORS_PATH} not found — using the BASE (non-fine-tuned) separator heads.")

model = model.to(device)
model.eval()

# ==========================================
# 2b. LOAD CLEARVOICE (forced onto CPU -- see _force_clearvoice_cpu above)
# ==========================================
cv_se = None
if ENHANCE_WITH_CLEARVOICE:
    try:
        from clearvoice import ClearVoice
        print("Loading ClearVoice MossFormer2_SE_48K on CPU "
              "(loading can take a bit, and inference will be noticeably slower than GPU)...")
        with _force_clearvoice_cpu():
            cv_se = ClearVoice(task='speech_enhancement', model_names=['MossFormer2_SE_48K'])
        print("✅ ClearVoice MossFormer2_SE_48K loaded!")
        try:
            _actual_device = next(cv_se.models[0].model.parameters()).device
            print(f"   [ClearVoice] Model parameters confirmed on: {_actual_device}")
        except Exception:
            pass
    except Exception as e:
        print(f"⚠️ Could not load ClearVoice SE ({e}). Continuing WITHOUT enhancement stage.")
        cv_se = None



# ==========================================
# 3. HELPER & ENHANCEMENT FUNCTIONS
# ==========================================
def is_speech_present(audio, sr=8000, return_duration=False):
    if len(audio) < sr * 0.5:
        has_speech = len(audio) > 0
        return (has_speech, 0.0) if return_duration else has_speech
    if sr != 16000:
        audio_16k = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    else:
        audio_16k = audio
    tensor_16k = torch.from_numpy(audio_16k).float().to(vad_device)
    with torch.no_grad():
        speech_timestamps = get_speech_timestamps(tensor_16k, vad_model, return_seconds=False)
    has_speech = len(speech_timestamps) > 0
    if not return_duration:
        return has_speech
    total_samples = sum(ts['end'] - ts['start'] for ts in speech_timestamps)
    return has_speech, total_samples / 16000.0

def _is_oom(exc):
    if isinstance(exc, MemoryError):
        return True
    if hasattr(torch.cuda, 'OutOfMemoryError') and isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

# ==========================================
# NOVELTY 1: Blind Quality Estimation (Self-Aware Pipeline)
# ==========================================
def assess_and_prune_tracks(separated, sample_rate=None, dup_threshold_db=None):
    """
    Blind, reference-free quality pass over DPRNN's raw separated tracks, run BEFORE the
    (expensive) ClearVoice enhancement/SR stages so compute is never spent on hallucinated or
    duplicated tracks.

    1. VAD ghost-track pruning: a track Silero VAD finds literally no speech in is almost
       certainly a hallucinated/near-silent decoder-head artifact. Dropped outright.
    2. Duplicate-track detection via pairwise SI-SDR (asteroid's pairwise_neg_sisdr, the same
       metric already used for WOLA chunk alignment below), NOT amplitude-envelope
       correlation or raw summed energy -- on heavily-overlapped LibriMix-style mixtures, two
       correctly-separated, simultaneously-active speakers still share a similar energy
       envelope/loudness, so envelope- or energy-based checks would false-positive on good
       separations. SI-SDR compares actual waveform structure and only saturates high when
       two tracks are genuinely near-identical.

    Returns: kept_indices, distinctness_pct (0-100, how separable the surviving tracks are
    from EACH OTHER -- not overall separation accuracy or audio quality), avg_sisdr_db,
    report_lines.
    """
    sample_rate = sample_rate or TARGET_SR
    dup_threshold_db = DUPLICATE_TRACK_SISDR_THRESHOLD_DB if dup_threshold_db is None else dup_threshold_db
    n = separated.shape[0]
    report_lines = []

    alive, durations = [], {}
    for i in range(n):
        has_speech, dur_s = is_speech_present(separated[i], sr=sample_rate, return_duration=True)
        durations[i] = dur_s
        if has_speech:
            alive.append(i)
        else:
            report_lines.append(f"   [Quality] ✂️  Track {i + 1}: no speech detected by VAD -> pruned (ghost track).")

    if len(alive) == 0:
        return [], None, None, report_lines

    dropped = set()
    pair_scores = []
    if len(alive) >= 2:
        try:
            tracks = torch.from_numpy(separated[alive]).float().unsqueeze(0)
            with torch.no_grad():
                pw_neg_sisdr = pairwise_neg_sisdr(tracks, tracks).squeeze(0)
            sisdr_db = -pw_neg_sisdr

            n_alive = len(alive)
            pairs = [(a, b) for a in range(n_alive) for b in range(a + 1, n_alive)]
            pair_scores = [(sisdr_db[a, b].item(), alive[a], alive[b]) for a, b in pairs]

            for score, orig_a, orig_b in sorted(pair_scores, key=lambda x: -x[0]):
                if orig_a in dropped or orig_b in dropped:
                    continue
                if score > dup_threshold_db:
                    if durations[orig_a] != durations[orig_b]:
                        loser = orig_a if durations[orig_a] < durations[orig_b] else orig_b
                    else:
                        loud_a = np.abs(separated[orig_a]).max()
                        loud_b = np.abs(separated[orig_b]).max()
                        loser = orig_a if loud_a < loud_b else orig_b
                    winner = orig_b if loser == orig_a else orig_a
                    dropped.add(loser)
                    report_lines.append(
                        f"   [Quality] ✂️  Track {loser + 1}: {score:.1f} dB SI-SDR match with Track "
                        f"{winner + 1} (> {dup_threshold_db:.0f} dB threshold) -> looks like a "
                        f"duplicate, dropping the one with less detected speech / lower peak level."
                    )
        except Exception as e:
            report_lines.append(f"   [Quality] ⚠️ Duplicate-track check failed ({e}) — skipping it, keeping all VAD-alive tracks.")
            dropped = set()

    kept = [i for i in alive if i not in dropped]

    distinctness_pct = None
    avg_sisdr_db = None
    if len(kept) >= 2:
        kept_set = set(kept)
        surviving_scores = [s for s, a, b in pair_scores if a in kept_set and b in kept_set]
        if surviving_scores:
            avg_sisdr_db = float(np.mean(surviving_scores))
            span = CONFIDENCE_SISDR_CEIL_DB - CONFIDENCE_SISDR_FLOOR_DB
            distinctness_pct = float(np.clip(
                100.0 * (1.0 - (avg_sisdr_db - CONFIDENCE_SISDR_FLOOR_DB) / span), 0.0, 100.0
            ))

    return kept, distinctness_pct, avg_sisdr_db, report_lines

def _normalize_clearvoice_return(x, model_name):
    if isinstance(x, dict):
        x = x.get(model_name, list(x.values())[0])
    if isinstance(x, (list, tuple)):
        x = x[0] if len(x) > 0 else None
    if isinstance(x, torch.Tensor):
        x = x.cpu().numpy()
    return x

def enhance_with_clearvoice(separated, sr_in=TARGET_SR, sr_out=ENHANCE_SR):
    if cv_se is None:
        return None

    peak = np.max(np.abs(separated), axis=1, keepdims=True) + 1e-9
    norm_factor = np.where(peak > 1.0, peak, 1.0)
    separated_norm = separated / norm_factor
    resampled = librosa.resample(separated_norm, orig_sr=sr_in, target_sr=sr_out).astype(np.float32)

    try:
        enhanced = cv_se(resampled, False)
    except RuntimeError as e:
        if not _is_oom(e):
            raise
        print("   [ClearVoice] ⚠️ Batched enhancement failed (OOM) — retrying speaker-by-speaker...")
        free_gpu_memory()
        enhanced = None

    if enhanced is not None:
        enhanced = _normalize_clearvoice_return(enhanced, 'MossFormer2_SE_48K')
        if isinstance(enhanced, np.ndarray) and enhanced.ndim == 1:
            enhanced = enhanced[np.newaxis, :]
        if isinstance(enhanced, np.ndarray):
            assert enhanced.shape[0] == separated.shape[0], (
                f"[ClearVoice] speaker-axis mismatch: got {enhanced.shape}, "
                f"expected first dim {separated.shape[0]}"
            )
        return enhanced

    enhanced_list = []
    for spk_idx in range(resampled.shape[0]):
        try:
            single = cv_se(resampled[spk_idx:spk_idx + 1], False)
            single = _normalize_clearvoice_return(single, 'MossFormer2_SE_48K')
            if isinstance(single, np.ndarray):
                single = single.squeeze()
            enhanced_list.append(single)
        except RuntimeError as e:
            if not _is_oom(e):
                raise
            print(f"   [ClearVoice] ⚠️ Speaker {spk_idx + 1} enhancement failed even alone — leaving raw.")
            enhanced_list.append(None)
        finally:
            free_gpu_memory()

    if all(e is None for e in enhanced_list):
        return None
    return enhanced_list



# ==========================================
# 4. VAD-GATED SEPARATION + ENHANCEMENT ENGINE
# ==========================================
def separate_audio(mixture_path, num_speakers=None):
    filename = os.path.basename(mixture_path)
    print("=" * 60)
    print(f"Processing: {filename}")

    mixture_tensor = wav_padded = slices = tf_rep = None
    est_masks_list = output_wavs = output_cat = None

    try:
        raw_mixture, sr = librosa.load(mixture_path, sr=TARGET_SR, mono=True)

        print("   [VAD Gate] Checking for human speech...")
        vad_input, _ = librosa.load(mixture_path, sr=16000, mono=True)
        if not is_speech_present(vad_input, sr=16000):
            print("   [VAD Gate] ⚠️ NO SPEECH DETECTED. Bypassing DPRNN. (0 speakers)")
            print("=" * 60 + "\n")
            return {"status": "no_speech", "message": "No speech detected in the audio file."}

        print("   [VAD Gate] ✅ Speech detected! Proceeding to Multi-Decoder DPRNN...")

        mixture_input = raw_mixture[np.newaxis, :]
        mixture_tensor = torch.from_numpy(mixture_input).float().to(device)

        T = mixture_tensor.size(-1)
        slice_size = 32000
        slice_stride = slice_size // 2
        T_padded = max(int(np.ceil(T / slice_stride)), 2) * slice_stride
        wav_padded = F.pad(mixture_tensor, (0, T_padded - T))

        slices = wav_padded.unfold(dimension=-1, size=slice_size, step=slice_stride)
        slice_nb = slices.size(1)
        slices = slices.squeeze(0).unsqueeze(1)

        with torch.no_grad():
            tf_rep = model.enc_activation(model.encoder(slices))
            est_masks_list = model.masker(tf_rep)

            if num_speakers is not None:
                est_spks = num_speakers
                print(f"   [Classifier] Bypassed. User specified: {est_spks} speakers")
            else:
                selector_input = est_masks_list[-1]
                selector_output = model.decoder_select.selector(selector_input).reshape(slice_nb, -1)
                avg_logits = selector_output.mean(dim=0)
    
                est_idx = avg_logits.argmax().item()
                est_spks = model.decoder_select.n_srcs[est_idx]
    
                print(f"   [Classifier] Final Decision: {est_spks} speakers")

            output_wavs, _ = model.decoder_select(est_masks_list, tf_rep, ground_truth=[est_spks] * slice_nb)
            output_wavs = output_wavs.squeeze(1)[:, :est_spks, :]

        output_cat = output_wavs.new_zeros(est_spks, slice_nb * slice_size)
        output_cat[:, :slice_size] = output_wavs[0]

        fade_window = torch.linspace(0, 1, slice_stride, device=output_wavs.device)
        fade_window = 0.5 * (1 - torch.cos(fade_window * np.pi))

        start = slice_stride
        for i in range(1, slice_nb):
            overlap_prev = output_cat[:, start : start + slice_stride].unsqueeze(0)
            overlap_next = output_wavs[i : i + 1, :, :slice_stride]
            pw_losses = pairwise_neg_sisdr(overlap_next, overlap_prev)
            _, best_indices = PITLossWrapper.find_best_perm(pw_losses)
            reordered = PITLossWrapper.reorder_source(output_wavs[i : i + 1, :, :], best_indices)

            prev_part = output_cat[:, start : start + slice_stride] * (1 - fade_window)
            new_part = reordered.squeeze(0)[:, :slice_stride] * fade_window
            output_cat[:, start : start + slice_stride] = prev_part + new_part

            output_cat[:, start + slice_stride : start + slice_size] += reordered.squeeze(0)[:, slice_stride:]
            start += slice_stride

        separated = output_cat[:, :T].cpu().numpy()
        print(f"📊 Raw separation done: {est_spks} tracks @ {TARGET_SR}Hz.")

        if BLIND_QUALITY_PRUNING:
            print("   [Quality] Running blind quality assessment on separated tracks...")
            kept_indices, distinctness_pct, avg_sisdr_db, quality_lines = assess_and_prune_tracks(
                separated, sample_rate=TARGET_SR
            )
            for line in quality_lines:
                print(line)

            if len(kept_indices) == 0:
                print("   [Quality] ⚠️ All separated tracks were pruned (no real speech found in any of them).")
                print("=" * 60 + "\n")
                return {"status": "no_speech", "message": "All separated tracks were pruned as pure noise."}

            if len(kept_indices) < est_spks:
                print(f"   [Quality] Kept {len(kept_indices)}/{est_spks} track(s) after pruning.")
            separated = separated[kept_indices]
            est_spks = len(kept_indices)

            if distinctness_pct is not None:
                print(f"   [Quality] Track Distinctness Score: {distinctness_pct:.0f}% "
                      f"(avg pairwise SI-SDR between surviving tracks: {avg_sisdr_db:.1f} dB — "
                      f"lower is more distinct; this is a blind heuristic proxy for track "
                      f"separability, not a validated MOS-style quality score).")

        enhanced = None
        if ENHANCE_WITH_CLEARVOICE and cv_se is not None:
            print(f"   [ClearVoice] Enhancing {est_spks} tracks (CPU -- may take a minute or two)...")
            try:
                enhanced = enhance_with_clearvoice(separated, sr_in=TARGET_SR, sr_out=ENHANCE_SR)
                if enhanced is not None:
                    print(f"   [ClearVoice] ✅ Enhancement done: {est_spks} tracks @ {ENHANCE_SR}Hz.")
                else:
                    print("   [ClearVoice] ⚠️ Enhancement produced nothing usable.")
            except Exception as e:
                print(f"   [ClearVoice] ⚠️ Enhancement failed ({e}). Falling back to raw only.")
                enhanced = None


        output_dir = os.path.join(SCRIPT_DIR, "separated_sources")
        os.makedirs(output_dir, exist_ok=True)
        input_basename = os.path.splitext(filename)[0]

        results = {
            "status": "success",
            "num_speakers_detected": est_spks,
            "distinctness_pct": distinctness_pct if BLIND_QUALITY_PRUNING else None,
            "avg_sisdr_db": avg_sisdr_db if BLIND_QUALITY_PRUNING else None,
            "tracks": []
        }

        for i in range(est_spks):
            src_raw = separated[i]
            peak = np.max(np.abs(src_raw)) + 1e-9
            if peak > 1.0:
                src_raw = src_raw / peak
            raw_path = os.path.join(output_dir, f"{input_basename}_speaker{i + 1}_raw_8k.wav")
            sf.write(raw_path, src_raw, TARGET_SR)
            print(f"💾 Saved raw track {i + 1} -> {raw_path}")

            src_enh = None
            if enhanced is not None and i < len(enhanced):
                src_enh = enhanced[i]

            enh_path = None
            if src_enh is not None:
                peak_e = np.max(np.abs(src_enh)) + 1e-9
                if peak_e > 1.0:
                    src_enh = src_enh / peak_e
                suffix = "enhanced_48k"
                enh_path = os.path.join(output_dir, f"{input_basename}_speaker{i + 1}_{suffix}.wav")
                sf.write(enh_path, src_enh, ENHANCE_SR)
                print(f"💾 Saved enhanced track {i + 1} -> {enh_path}")
            
            results["tracks"].append({
                "speaker_idx": i + 1,
                "raw_path": raw_path,
                "enh_path": enh_path
            })

        print("=" * 60 + "\n")
        return results

    finally:
        del mixture_tensor, wav_padded, slices, tf_rep, est_masks_list, output_wavs, output_cat
        free_gpu_memory()
        
    st.subheader("Emotion Analysis")

    for speaker, result in emotion_results.items():

        with st.expander(speaker):

            st.metric(
            "Dominant Emotion",
            result["dominant_emotion"]
            )

            st.metric(
            "Confidence",
            f"{result['confidence']*100:.1f}%"
            )

            from emotion_dashboard import render_emotion_dashboard
            render_emotion_dashboard(emotion_results)
# ==========================================
# 5. RUN SEPARATION ON YOUR FILES
# ==========================================
# We now rely on app.py for execution, so we skip standard testing logic here unless run directly.
if __name__ == "__main__":
    FILES_TO_PROCESS = [
        os.path.join(SCRIPT_DIR, "test_audio.wav")
    ]
    
    print(f"\nFound {len(FILES_TO_PROCESS)} file(s) to process...\n")
    
    for file_path in FILES_TO_PROCESS:
        if not os.path.exists(file_path):
            print(f"⚠️ File not found: {file_path}")
            continue
        try:
            print(separate_audio(file_path))
        except Exception as e:
            print(f"❌ {os.path.basename(file_path)} failed with an unexpected error: {e}")
            free_gpu_memory()
