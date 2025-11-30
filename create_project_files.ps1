# create_project_files.ps1
# Run this from C:\Users\Sourav\elephant-skin-detector

Write-Host "Creating project structure and files..."

# Ensure root
$root = Get-Location

# Create directories
$dirs = @(
  "backend",
  "backend\uploads",
  "frontend",
  "frontend\src",
  "frontend\src\components",
  "train",
  "train\data\train",
  "models"
)
foreach ($d in $dirs) {
  $p = Join-Path $root $d
  if (-not (Test-Path $p)) { New-Item -ItemType Directory -Path $p | Out-Null }
}

# ===== BACKEND FILES =====
$backend = Join-Path $root "backend"

# app.py
$app_py = @'
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
from predict_utils import allowed_file, save_upload_file_tmp, run_image_inference, process_video

app = FastAPI(title="Elephant Skin Disease Detector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):
    if not allowed_file(file.filename):
        raise HTTPException(status_code=400, detail="Invalid file type")
    tmp = await save_upload_file_tmp(file, UPLOAD_DIR)
    try:
        result = run_image_inference(tmp)
        return JSONResponse(result)
    finally:
        try:
            os.remove(tmp)
        except Exception:
            pass

@app.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".mp4",".mov",".avi",".mkv")):
        raise HTTPException(status_code=400, detail="Invalid video type")
    tmp = await save_upload_file_tmp(file, UPLOAD_DIR)
    try:
        timeline = process_video(tmp)
        return JSONResponse({"timeline": timeline})
    finally:
        try:
            os.remove(tmp)
        except Exception:
            pass

@app.get("/diseases")
async def diseases():
    info = {
        "dermatitis": {
            "display_name": "Dermatitis",
            "symptoms": "Redness, scaling, itchiness",
            "first_aid": "Keep area clean. Apply saline; avoid home medicines. Arrange vet consult."
        },
        "ulcer": {
            "display_name": "Ulcer / open wound",
            "symptoms": "Open sores or ulcerations, possible bleeding or discharge",
            "first_aid": "Control bleeding with soft pressure, clean with saline, arrange vet."
        },
        "hyperkeratosis": {
            "display_name": "Hyperkeratosis",
            "symptoms": "Thickened, rough or horn-like skin patches",
            "first_aid": "Avoid excessive scrubbing; consult vet for topical treatment."
        },
        "parasitic_infection": {
            "display_name": "Parasitic Infection",
            "symptoms": "Visible parasites, irritation, localized lesions",
            "first_aid": "Isolate if possible. Clean affected areas and contact a vet."
        },
        "no_disease": {
            "display_name": "No obvious disease",
            "symptoms": "No visible lesions in submitted area",
            "first_aid": "Observe; consult a vet if concerned."
        }
    }
    return info

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
'@
Set-Content -Path (Join-Path $backend "app.py") -Value $app_py -Encoding UTF8

# predict_utils.py
$predict_utils = @'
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
'@
Set-Content -Path (Join-Path $backend "predict_utils.py") -Value $predict_utils -Encoding UTF8

# model.py
$model_py = @'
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
'@
Set-Content -Path (Join-Path $backend "model.py") -Value $model_py -Encoding UTF8

# requirements.txt
$reqs = @'
fastapi
uvicorn
aiofiles
python-multipart
Pillow
numpy
tensorflow==2.11.0
opencv-python
'@
Set-Content -Path (Join-Path $backend "requirements.txt") -Value $reqs -Encoding UTF8

# Dockerfile (backend)
$docker_backend = @'
FROM python:3.10-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -r requirements.txt
CMD ["python", "app.py"]
'@
Set-Content -Path (Join-Path $backend "Dockerfile") -Value $docker_backend -Encoding UTF8

# ===== FRONTEND FILES =====
$frontend = Join-Path $root "frontend"

# index.html
$index_html = @'
<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Elephant Skin Detector</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.jsx"></script>
  </body>
</html>
'@
Set-Content -Path (Join-Path $frontend "index.html") -Value $index_html -Encoding UTF8

# package.json
$package_json = @'
{
  "name": "elephant-skin-frontend",
  "version": "0.0.1",
  "private": true,
  "scripts": {
    "dev": "vite",
    "build": "vite build",
    "preview": "vite preview"
  },
  "dependencies": {
    "react": "18.2.0",
    "react-dom": "18.2.0"
  },
  "devDependencies": {
    "vite": "^5.0.0",
    "@vitejs/plugin-react": "^4.0.0"
  }
}
'@
Set-Content -Path (Join-Path $frontend "package.json") -Value $package_json -Encoding UTF8

# vite.config.js
$vcfg = @'
import { defineConfig } from "vite"
import react from "@vitejs/plugin-react"

export default defineConfig({
  plugins: [react()],
  server: { port: 5173 }
})
'@
Set-Content -Path (Join-Path $frontend "vite.config.js") -Value $vcfg -Encoding UTF8

# src files
$src = Join-Path $frontend "src"
Set-Content -Path (Join-Path $src "main.jsx") -Value @'
import React from "react"
import { createRoot } from "react-dom/client"
import App from "./App"
import "./index.css"

createRoot(document.getElementById("root")).render(<App />)
'@ -Encoding UTF8

Set-Content -Path (Join-Path $src "index.css") -Value @'
body { font-family: Inter, system-ui, Arial; margin: 0; padding: 0; background:#f7fafc }
.container { max-width: 900px; margin: 40px auto; padding: 20px; background: white; border-radius: 8px; box-shadow: 0 4px 14px rgba(0,0,0,0.06)}
button { padding: 8px 12px; border-radius: 6px; cursor: pointer }
.preview { max-width: 320px; max-height: 240px; object-fit: contain; border-radius:6px }
'@ -Encoding UTF8

Set-Content -Path (Join-Path $src "App.jsx") -Value @'
import React from "react"
import UploadImage from "./components/UploadImage"

export default function App(){
  return (
    <div className="container">
      <h1>Elephant Skin Disease Detector (Demo)</h1>
      <p>Upload an image or short video of an elephant's skin to get a diagnosis suggestion.</p>
      <UploadImage />
    </div>
  )
}
'@ -Encoding UTF8

$components = Join-Path $src "components"
Set-Content -Path (Join-Path $components "UploadImage.jsx") -Value @'
import React, {useState} from "react"

export default function UploadImage(){
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)

  function onFileChange(e){
    const f = e.target.files[0]
    if(!f) return
    setFile(f)
    const url = URL.createObjectURL(f)
    setPreview(url)
  }

  async function submitImage(e){
    e.preventDefault()
    if(!file) return alert('Choose a file')
    setLoading(true)
    const fd = new FormData()
    fd.append('file', file)
    try{
      const res = await fetch('http://localhost:8000/upload-image',{method:'POST', body: fd})
      if(!res.ok) {
        const txt = await res.text()
        throw new Error(txt || 'Server error')
      }
      const json = await res.json()
      setResult(json)
    }catch(err){
      alert('Upload failed: '+err.message)
    }finally{
      setLoading(false)
    }
  }

  return (
    <div>
      <form onSubmit={submitImage}>
        <input type="file" accept="image/*,video/*" onChange={onFileChange} />
        <div style={{marginTop:10}}>
          <button type="submit" disabled={loading}>{loading? 'Analyzing...':'Upload & Analyze'}</button>
        </div>
      </form>
      {preview && <div style={{marginTop:12}}><img src={preview} alt="preview" className="preview"/></div>}
      {result && (
        <div style={{marginTop:12}}>
          <h3>Result</h3>
          <pre style={{whiteSpace:'pre-wrap'}}>{JSON.stringify(result,null,2)}</pre>
        </div>
      )}
    </div>
  )
}
'@ -Encoding UTF8

# ===== TRAINING FILES =====
$train = Join-Path $root "train"
Set-Content -Path (Join-Path $train "train.py") -Value @'
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import os

DATA = "data/train"
IMG_SIZE = (224, 224)
BATCH = 16
EPOCHS = 10

# Directory structure: data/train/<class_name>/*.jpg
datagen = ImageDataGenerator(
    rescale=1.0/255.0,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    brightness_range=(0.8, 1.2),
    horizontal_flip=True
)

train_gen = datagen.flow_from_directory(DATA, target_size=IMG_SIZE, batch_size=BATCH, subset="training")
val_gen = datagen.flow_from_directory(DATA, target_size=IMG_SIZE, batch_size=BATCH, subset="validation")

base = tf.keras.applications.EfficientNetB0(include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), pooling="avg", weights="imagenet")
base.trainable = False

x = layers.Dense(256, activation="relu")(base.output)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(train_gen.num_classes, activation="softmax")(x)
model = models.Model(inputs=base.input, outputs=outputs)

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)

# Optional fine-tuning
base.trainable = True
for layer in base.layers[:-20]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_gen, validation_data=val_gen, epochs=5)

os.makedirs("../models", exist_ok=True)
model.save("../models/effnet_skin_saved")
print("Saved model to ../models/effnet_skin_saved")
'@ -Encoding UTF8

Set-Content -Path (Join-Path $train "dataset_format.md") -Value @'
Place your labelled training images in the `train/data/train/` folder, with one subfolder per class name. Example:

train/data/train/
  dermatitis/
    img001.jpg
    img002.jpg
  ulcer/
    img010.jpg
  no_disease/
    healthy1.jpg

Classes should match the CLASS_NAMES used in backend/model.py
'@ -Encoding UTF8

# models/README.md
Set-Content -Path (Join-Path $root "models\README.md") -Value "Place trained TensorFlow SavedModel folder here named `effnet_skin_saved`." -Encoding UTF8

# docker-compose.yml at root
$dc = @'
version: "3.8"
services:
  backend:
    image: tensorflow/tensorflow:2.11.0
    container_name: elephant-backend
    working_dir: /app
    volumes:
      - ./backend:/app
      - ./models:/app/../models
    ports:
      - "8000:8000"
    command: /bin/bash -c "pip install --no-cache-dir fastapi uvicorn aiofiles python-multipart Pillow numpy opencv-python && python app.py"
  frontend:
    image: node:18
    container_name: elephant-frontend
    working_dir: /app
    volumes:
      - ./frontend:/app
    ports:
      - "5173:5173"
    command: /bin/bash -c "npm install && npm run dev -- --host 0.0.0.0"
'@
Set-Content -Path (Join-Path $root "docker-compose.yml") -Value $dc -Encoding UTF8

# .gitignore
$gitignore = @'
# Python
venv/
__pycache__/
*.pyc
*.pyo
*.pyd

# node
node_modules/
dist/
.env

# models & uploads
models/effnet_skin_saved/
backend/uploads/

# OS
.DS_Store
Thumbs.db
'@
Set-Content -Path (Join-Path $root ".gitignore") -Value $gitignore -Encoding UTF8

# README.md
$readme = @'
# Elephant Skin Disease Detector - Starter

This project includes a demo backend (FastAPI + TensorFlow), frontend (React + Vite), and training scripts.

## Local quick test (using Docker - recommended to avoid Python/TensorFlow local installs)

1. Install Docker Desktop for Windows.
2. From project root:
   docker compose up --build
3. Backend: http://localhost:8000
   Frontend: http://localhost:5173

## Or run locally (requires Python 3.10 and Node.js)
See backend/requirements.txt and train/train.py

'@
Set-Content -Path (Join-Path $root "README.md") -Value $readme -Encoding UTF8

Write-Host "All files created. Listing key files:"
Get-ChildItem -Recurse -Depth 2 | Where-Object { $_.PSIsContainer -eq $false } | Select-Object FullName | Out-String | Write-Host

Write-Host "`nNEXT STEPS:"
Write-Host "1) If you prefer Docker (no Python install needed), run:"
Write-Host "   docker compose up --build"
Write-Host "2) To run locally (Python): install Python 3.10, create venv in backend, activate, pip install -r backend/requirements.txt, then run backend/app.py. Start frontend with npm in frontend/."
Write-Host "3) To push to git: git init, add remote, push. For Vercel: push to GitHub and connect Vercel for frontend; deploy backend independently (Render/Heroku/Cloud)."

Write-Host "`nScript finished."
