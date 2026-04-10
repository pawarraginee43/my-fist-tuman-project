import random

class_names = ["Glioma", "Meningioma", "Pituitary Tumor", "No Tumor"]

def load_model():
    class DummyModel:
        def predict(self, x):
            # Return random probabilities for 4 classes
            probs = [random.random() for _ in range(4)]
            total = sum(probs)
            return [p / total for p in probs]  # Normalize to sum to 1

    return DummyModel()