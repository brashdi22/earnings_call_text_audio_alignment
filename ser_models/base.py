# ser_models/base.py

from abc import ABC, abstractmethod
import numpy as np
import torch

class BaseEmotionModel(ABC):
    """
    Abstract base class for speech emotion regression models.

    All derived models must implement `predict`, accepting:
      - signal: np.ndarray - single-channel audio samples
      - sr: int - sampling rate in Hz
    and returning:
      - a dictionary with 2 entries:
            - 'model': str - name of the model used for prediction
            - 'results': the output for predictions (logits or probabilities, depending on the model)

    """

    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    @abstractmethod
    def predict(
        self,
        signal: np.ndarray,
        sr: int
    ) -> dict:
        pass
