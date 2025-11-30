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
