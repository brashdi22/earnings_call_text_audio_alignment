# ser_models/whisper.py

# Code adapted from https://huggingface.co/firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3

import numpy as np
import torch
from transformers import AutoModelForAudioClassification, AutoFeatureExtractor
from .base import BaseEmotionModel

class WhisperModel(BaseEmotionModel):
    def __init__(self, model_loc: str = "firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3", max_duration: float = 30.0, model_name: str = 'whisper'):
        super().__init__()
        self.model_name = model_name
        self.model = AutoModelForAudioClassification.from_pretrained(model_loc).to(self.device).eval()
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_loc, do_normalize=True)
        self.output_type = 'categorical'
        self.max_duration = max_duration

    def preprocess_audio(self, signal: np.ndarray) -> dict:
        audio = np.squeeze(signal)
        sr = self.feature_extractor.sampling_rate
        max_len = int(sr * self.max_duration)

        if len(audio) > max_len:
            audio = audio[:max_len]
        else:
            pad_len = max_len - len(audio)
            audio = np.pad(audio, (0, pad_len), "constant")

        return self.feature_extractor(audio, sampling_rate=sr, max_length=max_len, truncation=True, return_tensors="pt")

    def predict(self, signal: np.ndarray, sr: int) -> np.ndarray:
        inputs = self.preprocess_audio(signal)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits.cpu().numpy()
        probs = torch.nn.functional.softmax(torch.tensor(logits), dim=1).numpy()
        return {
            'model': self.model_name,
            'results': probs
        }
