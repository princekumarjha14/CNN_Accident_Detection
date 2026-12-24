import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)

# flow_from_directory printed: {'Accident': 0, 'Non Accident': 1}
# The model ends in a sigmoid, so its output is P(class 1) = P("Non Accident").
LABELS = {0: "Accident", 1: "Non Accident"}


def preprocess(image: Image.Image) -> np.ndarray:
    """Same steps as the training generators: RGB, 224x224, nearest-neighbour resize, divide by 255."""
    img = image.convert("RGB").resize(IMG_SIZE, Image.NEAREST)
    arr = np.asarray(img, dtype="float32") / 255.0
    return np.expand_dims(arr, axis=0)


def predict(model, image: Image.Image, threshold: float = 0.5):
    """Return (label, p_accident, p_non_accident)."""
    p_non_accident = float(model.predict(preprocess(image), verbose=0)[0][0])
    p_accident = 1.0 - p_non_accident
    label = LABELS[1] if p_non_accident >= threshold else LABELS[0]
    return label, p_accident, p_non_accident
