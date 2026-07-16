<div align="center">
  <h1>🎙️ VoiceSplit AI</h1>
  <p><strong>End-to-End Variable-Speaker Speech Separation & Enhancement Pipeline</strong></p>
</div>

<br />

VoiceSplit AI is an advanced, fully integrated pipeline designed to take noisy, real-world audio containing an unknown number of overlapping speakers (up to 5), isolate each individual voice, prune out hallucinations, and upscale the raw tracks to studio-quality 48kHz audio.

Instead of relying on single models that force users to guess the speaker count, this pipeline integrates multiple state-of-the-art architectures with custom logic to handle the entire lifecycle of speech separation autonomously.

It also features a **beautiful, fully responsive Streamlit Web UI** for seamless local execution.

---

## 🌟 Novelties & Key Features

To make this project stand out from standard baselines, we engineered several custom algorithmic features directly into the pipeline:

### 1. Multi-Decoder Architecture with Classifier Bypass
We utilize a Fine-Tuned Multi-Decoder DPRNN. The model first passes the audio through a **Classifier Head** to mathematically predict the number of active speakers. It then automatically routes the audio to the specific **Decoder Head** trained for that exact number of people.
* **Manual Override:** If the user knows the speaker count, the pipeline dynamically bypasses the classifier and directly engages the requested decoder.

### 2. VAD-Gated Front-End (0-Speaker Handling)
Standard separation models hallucinate wildly when fed pure noise (0 speakers), trying to force speech out of static. 
* We integrated **Silero Voice Activity Detection (VAD)** as a gatekeeper. If the audio is pure background noise, the pipeline immediately halts and returns a clean warning, saving massive computational overhead.

### 3. Blind Quality Estimation (Hallucination Control)
When models struggle with complex overlaps, they often output "ghost tracks" (pure noise) or "duplicate tracks" (the same person separated twice). We built custom pruning logic:
* **Ghost Track Pruning:** Uses localized VAD on the individual *output* tracks. If a separated track contains no actual speech, it is silently deleted.
* **Duplicate Detection (SI-SDR Scoring):** Calculates the pairwise SI-SDR (Scale-Invariant Signal-to-Distortion Ratio) between all output tracks. If two tracks are mathematically near-identical, the quieter one is dropped.
* **Track Distinctness Score:** This same mathematical framework generates a confidence score displayed in the UI, letting the user know how distinct the separated voices actually are.

### 4. Hybrid GPU/CPU Routing
Speech separation (DPRNN) requires massive VRAM, but Speech Enhancement (MossFormer2) is even heavier. 
* To prevent Out-Of-Memory (OOM) crashes on consumer hardware, the pipeline forces the Separation model to run on the **GPU** while explicitly routing the super-resolution Enhancement model to the **CPU**. 

### 5. WOLA (Weight Overlap-Add) Cross-Fading
To handle long audio files without memory crashes, the audio is sliced into chunks. We implemented a custom **Hann Window Overlap-Add** system to seamlessly cross-fade these chunks back together, eliminating the harsh clicking artifacts usually present in chunked audio processing.

---

## 🚀 Installation & Local Setup

### Prerequisites
- Python 3.10 or 3.11
- Git
- (Optional but recommended) NVIDIA GPU for faster separation.

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/voicesplit-ai.git
cd voicesplit-ai
```

### 2. Set Up a Virtual Environment
```bash
python -m venv .venv
# Activate on Windows:
.venv\Scripts\activate
# Activate on Mac/Linux:
source .venv/bin/activate
```

### 3. Install Core Dependencies
Install the required PyTorch and numerical libraries:
```bash
pip install -r requirements.txt
```
*(Note: We specifically pin `numpy==1.26.4` to maintain compatibility with PyTorch 2.2.2).*

### 4. Install ClearerVoice-Studio (Enhancement Model)
The MossFormer2 enhancement model requires the official ClearerVoice library. We have provided a script to download and install it directly from the source:
```bash
python install_cv.py
```

### 5. Download the Fine-Tuned Weights
Ensure the following model weights are present in the root directory:
- `fine_tuned_selector_v2.pth`
- `fine_tuned_separators_v2.pth`

*(If you are hosting this on GitHub, mention here where users can download these `.pth` files if they are too large for Git LFS).*

---

## 🖥️ Running the Streamlit Web App

Once installed, you can launch the beautiful web interface locally:

```bash
streamlit run app.py
```

1. Open your browser to `http://localhost:8501`.
2. **Upload** any `.wav` file containing overlapping speakers.
3. Select **Automatic Detection** or specify the number of speakers manually.
4. Click **Separate & Enhance Audio**.
5. The pipeline will process the audio and provide you with playback cards for both the **Raw 8kHz Separation** and the **Studio-Quality 48kHz Enhanced** outputs.

---

## 🛠️ Project Structure
- `app.py`: The responsive Streamlit frontend.
- `run_pipeline.py`: The core algorithmic engine (VAD, DPRNN, Pruning, WOLA, Enhancement).
- `custom_model.py`: The PyTorch architecture definitions for the Multi-Decoder DPRNN.
- `install_cv.py`: Setup script for the ClearerVoice dependencies.

---
*Built for advanced audio intelligence and pristine speech recovery.*
