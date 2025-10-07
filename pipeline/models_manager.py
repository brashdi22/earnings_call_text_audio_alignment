from ser_models import (
    DawnModel,
    WhisperModel,
    FinVoc2VecModel
)

class ModelsManager:
    def __init__(self):
        self.models = {
            'dawn': DawnModel(),
            'whisper': WhisperModel(),
            'finvoc2vec': FinVoc2VecModel()
        }

    def apply_models(self, signal, sr=16000):
        results = {}
        for name, model in self.models.items():
            try:
                output = model.predict(signal, sr)
                results[name] = output
            except Exception as e:
                print(f'{name} — Error during prediction: {e}')
        return results
