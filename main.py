from pathlib import Path

from fastapi import FastAPI, UploadFile

from predict import predict

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "data" / "catboost_model.pkl"
TRAIN_STATS_PATH = BASE_DIR / "data" / "train_stats.pkl"

app = FastAPI()


@app.post("/predict")
async def predict_route(
    file: UploadFile,
    model_path: Path = MODEL_PATH,
    train_stats_path: Path = TRAIN_STATS_PATH,
) -> dict[str, list[int]]:
    content = await file.read()
    return {
        "preds": predict(data=content, model_path=model_path, train_stats_path=train_stats_path)
    }
