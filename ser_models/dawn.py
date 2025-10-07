# ser_models/dawn.py

# Code adapted from https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim

import numpy as np
import torch
import torch.nn as nn
from transformers import Wav2Vec2Processor
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    Wav2Vec2Model,
    Wav2Vec2PreTrainedModel,
)
from .base import BaseEmotionModel

class RegressionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features, **kwargs):
        x = self.dropout(features)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        return self.out_proj(x)
    

class EmotionModel(Wav2Vec2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.classifier = RegressionHead(config)
        self.init_weights()
        self.eval()

    def forward(self, input_values):
        outputs = self.wav2vec2(input_values)
        hidden_states = outputs[0]
        hidden_states = torch.mean(hidden_states, dim=1)
        logits = self.classifier(hidden_states)

        return hidden_states, logits
    

class DawnModel(BaseEmotionModel):
    """Wrapper for the Dawn SER model."""

    def __init__(
        self,
        model_name: str = 'dawn',
        model_loc: str = 'audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim'
    ):  
        # self.config = EmotionModel.config
        super().__init__()
        self.model_name = model_name
        self.processor = Wav2Vec2Processor.from_pretrained(model_loc)
        self.model = EmotionModel.from_pretrained(model_loc).to(self.device)
        self.model.eval()

    def predict(self, signal: np.ndarray, sr: int = 16000) -> np.ndarray:
        inputs = self.processor(signal, sampling_rate=sr, return_tensors="pt", padding=True).input_values
        inputs = inputs.to(self.device)
        with torch.no_grad():
            hidden, logits = self.model(inputs)

        return {
            'model': self.model_name,
            'results': logits.detach().cpu().numpy()
        }