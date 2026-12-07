# Spaceship Titanic — Data Science Project

An end-to-end data science project based on the [Kaggle competition](https://www.kaggle.com/competitions/spaceship-titanic). The goal is to predict which passengers were transported by an anomaly.

I built this project as a part of my Data Science & Machine Learning journey and it has a complete pipeline from exploratory data analysis (EDA), feature engineering, data preprocessing and model comparison straight to a FastAPI app with Docker containerization.

The full analysis lives in `notebooks/Spaceship_Titanic_v3.ipynb`.

## Problem Statement

Task Type: Binary Classification  
Target: Transported Status (True / False)  
Metric: Classification Accuracy  
Data: 8693 passengers in the training set and 4277 in the test set

## Results

The final model is a **CatBoost** with parameters `depth=10` and `iterations=1000`. The test set accuracy score is **0.80570**, which corresponds to a **948th** position in the leaderboard (at the moment of writing). For comparison, position 10 has a score of **0.83680**.

## Installation

### Option 1 — running without Docker

```bash
# 1. Clone the repository
git clone https://github.com/ash1ra/Spaceship-Titanic.git
cd Spaceship-Titanic

# 2. Create virtual environment and install dependencies
uv sync --frozen

# 3. Start the API on localhost
uv run fastapi run
```

### Option 2 — running with Docker

```bash
# 1. Clone the repository
git clone https://github.com/ash1ra/Spaceship-Titanic.git
cd Spaceship-Titanic

# 2. Build the image
sudo docker build -t spaceship-titanic .

# 3. Run the container
sudo docker run -p 8000:80 spaceship-titanic
```
