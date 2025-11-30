import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from PIL import Image
import os

CLASS_NAMES = ["no_disease", "dermatitis", "ulcer", "hyperkeratosis", "parasitic_infection"]
MODEL_PATH = os.path.join("..", "models", "effnet_skin_saved")

class SkinDiseaseModel:
    def __init__(self):
        if os.path.exists(MODEL_PATH):
            self.model = tf.keras.models.load_model(MODEL_PATH)
            print("Loaded model from", MODEL_PATH)
        else:
            print("No saved model found at", MODEL_PATH, "- building untrained baseline model.")
            base = tf.keras.applications.EfficientNetB0(
                include_top=False,
                input_shape=(224, 224, 3),
                pooling="avg",
                weights="imagenet"
            )
            x = layers.Dense(256, activation="relu")(base.output)
            x = layers.Dropout(0.3)(x)
            out = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
            self.model = models.Model(inputs=base.input, outputs=out)

    def preprocess_pil(self, img: Image.Image):
        img = img.resize((224, 224))
        arr = np.array(img).astype("float32") / 255.0
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        arr = np.expand_dims(arr, 0)
        return arr

    def predict_pil(self, img: Image.Image):
        x = self.preprocess_pil(img)
        probs = self.model.predict(x)[0]
        idx = int(np.argmax(probs))
        return {
            "label": CLASS_NAMES[idx],
            "confidence": float(probs[idx]),
            "all_probs": {c: float(p) for c, p in zip(CLASS_NAMES, probs)}
        }

    def disease_info(self):
        return {
            "dermatitis": {"display_name": "Dermatitis", "symptoms": "redness, scaling", "first_aid": "clean with saline; seek vet"},
            "ulcer": {"display_name": "Ulcer", "symptoms": "open sore", "first_aid": "control bleeding; clean; vet"},
            "hyperkeratosis": {"display_name": "Hyperkeratosis", "symptoms": "thickened skin", "first_aid": "avoid scrubbing; consult vet"},
            "parasitic_infection": {"display_name": "Parasitic Infection", "symptoms": "visible parasites, irritation", "first_aid": "isolate if possible; consult vet"},
            "no_disease": {"display_name": "No obvious disease", "symptoms": "no visible lesions", "first_aid": "observe; consult vet if unsure"}
        }
