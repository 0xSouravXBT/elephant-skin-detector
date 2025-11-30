import os
import aiofiles
from PIL import Image
import cv2
from model import SkinDiseaseModel

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SkinDiseaseModel()
    return _model

async def save_upload_file_tmp(upload, folder: str):
    os.makedirs(folder, exist_ok=True)
    safe_name = upload.filename.replace(" ", "_")
    path = os.path.join(folder, safe_name)
    async with aiofiles.open(path, "wb") as out_file:
        content = await upload.read()
        await out_file.write(content)
    return path

def allowed_file(filename: str):
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXT

def run_image_inference(path: str):
    model = get_model()
    img = Image.open(path).convert("RGB")
    pred = model.predict_pil(img)
    info = model.disease_info() if hasattr(model, "disease_info") else {}
    return {"prediction": pred, "disease_info": info.get(pred["label"], {})}

def process_video(path: str, fps_sample: float = 1.0, max_frames: int = 30):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = int(max(1, round(fps / fps_sample)))
    timeline = []
    idx = 0
    sampled = 0
    model = get_model()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            pred = model.predict_pil(pil)
            timeline.append({"frame_index": idx, "prediction": pred})
            sampled += 1
            if sampled >= max_frames:
                break
        idx += 1

    cap.release()
    return timeline
