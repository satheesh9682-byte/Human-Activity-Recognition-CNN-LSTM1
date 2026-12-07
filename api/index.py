
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from predict import predict_video

app = FastAPI(
    title="Human Activity Recognition API",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {
        "message": "Human Activity Recognition API is running",
        "status": "success"
    }

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):

    allowed = [".mp4", ".avi", ".mov", ".mkv"]

    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format"
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp:
            temp_path = temp.name

            while chunk := await file.read(1024 * 1024):
                temp.write(chunk)

        result = predict_video(temp_path)

        return {
            "status": "success",
            "activity": result["activity"],
            "confidence": result["confidence"],
            "all_scores": result["all_scores"]
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:
        await file.close()

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
