# ser_models/finvoc2vec.py

# Code adapted from https://huggingface.co/waiv/FinVoc2Vec

import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor, AutoModel
from .base import BaseEmotionModel

class FinVoc2VecModel(BaseEmotionModel):
    """
    Supports 'negative', 'neutral', 'positive' labels.
    """

    def __init__(self, model_loc: str = 'waiv/FinVoc2Vec', model_name: str = 'finvoc2vec'):
        super().__init__()
        self.model_name = model_name
        self.model = AutoModel.from_pretrained(model_loc, trust_remote_code=True).to(self.device)
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_loc)
        self.id2label = {v: k for k, v in self.model.config.label2id.items()}
        self.output_type = 'categorical'

    def predict(self, signal: np.ndarray, sr: int) -> np.ndarray:
        signal = np.squeeze(signal)

        inputs = self.feature_extractor(
            [signal],
            sampling_rate=sr,
            padding=True,
            truncation=False,
            return_tensors='pt'
        )

        input_values = inputs.input_values.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)

        with torch.no_grad():
            model_output = self.model(input_values, attention_mask=attention_mask)

        logits = model_output['logits'].to(torch.float32).to('cpu')
        probs = torch.nn.functional.softmax(logits, dim=1).numpy()

        return {
            'model': self.model_name,
            'results': probs
        }