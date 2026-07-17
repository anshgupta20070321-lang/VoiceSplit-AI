"""
ser_model.py

Pure Hugging Face Transformers SER backend. SpeechBrain has been fully
removed to avoid its eager, unrelated k2 backend import
(speechbrain.integrations.k2_fsa -> ModuleNotFoundError: k2) that fires
on SpeechBrain >=1.1 even though the emotion model itself never uses k2.

Model: superb/wav2vec2-base-superb-er
- Backbone: wav2vec2-base (S3PRL SUPERB Emotion Recognition head)
- Classes: neutral, happy, sad, angry -- same 4 labels as the previous
  SpeechBrain IEMOCAP backend, so downstream label handling is unaffected.
- Native transformers AutoModelForAudioClassification, no custom pymodule
  loading, no extra runtime dependencies beyond transformers/torch.

Public API is unchanged: SERModel.get_instance(device=None).predict_batch(segments)
still returns List[Tuple[human_readable_label: str, confidence: float]].
"""

import logging
from typing import List, Tuple, Optional, Union

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

logger = logging.getLogger("ser_model")
logging.basicConfig(level=logging.INFO)


class SERModelLoadError(RuntimeError):
    """Raised when the SER model fails to load."""


class SERModel:
    """
    Singleton wrapper around a Hugging Face wav2vec2 audio-classification
    model for speech emotion recognition. Call SERModel.get_instance()
    everywhere -- weights are loaded onto the device exactly once per process.
    """

    _instance: Optional["SERModel"] = None

    MODEL_ID = "superb/wav2vec2-base-superb-er"
    SAMPLE_RATE = 16000

    # Model's native id2label uses short IEMOCAP-style codes; normalize to
    # the same human-readable strings the SpeechBrain backend produced.
    RAW_LABEL_TO_HUMAN = {
        "neu": "Neutral",
        "hap": "Happy",
        "sad": "Sad",
        "ang": "Angry",
    }

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"[SERModel] Loading '{self.MODEL_ID}' on device='{self.device}'")

        try:
            self.feature_extractor = AutoFeatureExtractor.from_pretrained(self.MODEL_ID)
            self.model = AutoModelForAudioClassification.from_pretrained(self.MODEL_ID)
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            raise SERModelLoadError(
                f"Failed to load Hugging Face SER model '{self.MODEL_ID}': {e}"
            ) from e

        # e.g. {0: 'neu', 1: 'hap', 2: 'sad', 3: 'ang'}
        self.id2label = self.model.config.id2label
        logger.info(f"[SERModel] Model loaded successfully. Labels: {list(self.id2label.values())}")

    @classmethod
    def get_instance(cls, device: Optional[str] = None) -> "SERModel":
        if cls._instance is None:
            cls._instance = cls(device=device)
        return cls._instance

    @torch.no_grad()
    def predict_batch(
        self, segments: List[Union[np.ndarray, torch.Tensor]]
    ) -> List[Tuple[str, float]]:
        """
        Run a single batched forward pass over a list of mono, 16kHz waveform
        arrays/tensors of shape (num_samples,). Returns a list of
        (emotion_label, confidence), one per input segment, in order.
        """
        if not segments:
            return []

        # Normalize to numpy float32 for the feature extractor.
        arrays = []
        for seg in segments:
            if isinstance(seg, torch.Tensor):
                seg = seg.detach().cpu().numpy()
            arrays.append(np.asarray(seg, dtype=np.float32))

        inputs = self.feature_extractor(
            arrays,
            sampling_rate=self.SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        logits = self.model(**inputs).logits
        probs = torch.nn.functional.softmax(logits, dim=-1)
        confidences, indices = torch.max(probs, dim=-1)

        results = []
        for idx, conf in zip(indices.tolist(), confidences.tolist()):
            raw_label = self.id2label[idx]
            human_label = self.RAW_LABEL_TO_HUMAN.get(raw_label, str(raw_label).capitalize())
            results.append((human_label, float(conf)))
        return results
