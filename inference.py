import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)
LABELS = {0: "Accident", 1: "Non Accident"}  # flow_from_directory order; sigmoid output = P(Non Accident)


def preprocess(image: Image.Image) -> np.ndarray:
    """Same steps as training: RGB, 224x224 nearest-neighbour resize, divide by 255."""
    img = image.convert("RGB").resize(IMG_SIZE, Image.NEAREST)
    return np.asarray(img, dtype="float32") / 255.0


def predict_batch(model, images) -> np.ndarray:
    """Return P(Accident) for each PIL image."""
    batch = np.stack([preprocess(im) for im in images])
    p_non = model.predict(batch, verbose=0).reshape(-1)
    return 1.0 - p_non.astype("float64")
