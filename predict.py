import pickle
from io import BytesIO
from pathlib import Path

import pandas as pd

from preprocessing import preprocess_data


def predict(data: bytes, model_path: Path, train_stats_path: Path) -> list[int]:
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    preds = model.predict(
        preprocess_data(
            df=pd.read_csv(BytesIO(data)),
            train_stats_path=train_stats_path,
        )
    ).tolist()

    return preds
