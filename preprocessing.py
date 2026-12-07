import pickle
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    cabin_splitted = df["Cabin"].str.split("/", expand=True)
    df["Cabin_Deck"] = cabin_splitted[0]
    df["Cabin_Num"] = cabin_splitted[1]
    df["Cabin_Side"] = cabin_splitted[2]

    df["Cabin_Group_Size"] = df["Cabin"].map(df["Cabin"].value_counts())

    passenger_id_splitted = df["PassengerId"].str.split("_", expand=True)
    df["Passenger_Group_ID"] = passenger_id_splitted[0]
    df["Passenger_Group_Position"] = passenger_id_splitted[1]
    df["Travel_Group_Size"] = df["Passenger_Group_ID"].map(df["Passenger_Group_ID"].value_counts())

    df["Total_Spending"] = (
        df["RoomService"] + df["FoodCourt"] + df["ShoppingMall"] + df["Spa"] + df["VRDeck"]
    )

    return df


def drop_rename_change_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=["PassengerId", "Cabin", "Name"])

    df = df.rename(
        columns={
            "HomePlanet": "Home_Planet",
            "CryoSleep": "Cryo_Sleep",
            "RoomService": "Room_Service",
            "FoodCourt": "Food_Court",
            "ShoppingMall": "Shopping_Mall",
            "VRDeck": "VR_Deck",
        }
    )

    cols = [
        "Home_Planet",
        "Destination",
        "Age",
        "Cryo_Sleep",
        "VIP",
        "Room_Service",
        "Food_Court",
        "Shopping_Mall",
        "Spa",
        "VR_Deck",
        "Total_Spending",
        "Cabin_Deck",
        "Cabin_Num",
        "Cabin_Side",
        "Cabin_Group_Size",
        "Passenger_Group_ID",
        "Passenger_Group_Position",
        "Travel_Group_Size",
    ]

    if "Transported" in df.columns:
        cols.append("Transported")

    df = df[cols]

    df["Home_Planet"] = df["Home_Planet"].astype("category")
    df["Destination"] = df["Destination"].astype("category")
    df["Cryo_Sleep"] = df["Cryo_Sleep"].astype("boolean")
    df["VIP"] = df["VIP"].astype("boolean")
    df["Cabin_Deck"] = df["Cabin_Deck"].astype("category")
    df["Cabin_Num"] = df["Cabin_Num"].astype("Int64")
    df["Cabin_Side"] = df["Cabin_Side"].astype("category")
    df["Cabin_Group_Size"] = df["Cabin_Group_Size"].astype("Int64").astype("category")
    df["Passenger_Group_ID"] = df["Passenger_Group_ID"].astype("Int64")
    df["Passenger_Group_Position"] = (
        df["Passenger_Group_Position"].astype("Int64").astype("category")
    )
    df["Travel_Group_Size"] = df["Travel_Group_Size"].astype("category")

    return df


def fill_missing_values(
    df: pd.DataFrame, train_stats: dict[str, str | float] | None = None
) -> tuple[pd.DataFrame, dict[str, str | float]]:
    categorical_stats = {
        "Home_Planet": "home_planet_moda",
        "Destination": "destination_moda",
        "Cryo_Sleep": "cryo_sleep_moda",
        "VIP": "vip_moda",
        "Cabin_Deck": "cabin_deck_moda",
        "Cabin_Side": "cabin_side_moda",
        "Cabin_Group_Size": "cabin_group_size_moda",
        "Passenger_Group_Position": "passenger_group_position_moda",
        "Travel_Group_Size": "travel_group_size_moda",
    }

    numerical_stats = {
        "Age": ("age_mean", "mean"),
        "Room_Service": ("room_service_median", "median"),
        "Food_Court": ("food_court_median", "median"),
        "Shopping_Mall": ("shopping_mall_median", "median"),
        "Spa": ("spa_median", "median"),
        "VR_Deck": ("vr_deck_median", "median"),
        "Total_Spending": ("total_spending_median", "median"),
        "Cabin_Num": ("cabin_num_median", "median"),
    }

    if train_stats is None:
        train_stats = {}

    for col, stat_name in categorical_stats.items():
        if col in df.columns:
            if stat_name not in train_stats:
                train_stats[stat_name] = df[col].mode().iloc[0]

            df[col] = df[col].fillna(train_stats[stat_name])

    for col, (stat_name, stat_method) in numerical_stats.items():
        if col in df.columns:
            if stat_name not in train_stats:
                train_stats[stat_name] = getattr(df[col], stat_method)()

            df[col] = df[col].fillna(train_stats[stat_name])

    return df, train_stats


def encode_features(
    df: pd.DataFrame, dummies: bool, cols_to_encode: list[str] | None = None
) -> pd.DataFrame:
    if not cols_to_encode:
        cols_to_encode = [
            "Home_Planet",
            "Destination",
            "Cabin_Deck",
            "Cabin_Group_Size",
            "Passenger_Group_Position",
            "Travel_Group_Size",
        ]

    for col in cols_to_encode:
        if col in df.columns:
            if dummies:
                df = pd.concat([df, pd.get_dummies(df[col], prefix=col, dtype="int8")], axis=1)
                df = df.drop(columns=[col])
            else:
                df[col] = df[col].cat.codes

    df["Cabin_Side"] = df["Cabin_Side"].cat.codes

    df["Cryo_Sleep"] = df["Cryo_Sleep"].astype("int8")
    df["VIP"] = df["VIP"].astype("int8")

    return df


def scale_features(
    df: pd.DataFrame,
    train_scaler: StandardScaler | None = None,
    cols_to_scale: list[str] | None = None,
) -> tuple[pd.DataFrame, StandardScaler]:
    if not cols_to_scale:
        cols_to_scale = [
            "Age",
            "Room_Service",
            "Food_Court",
            "Shopping_Mall",
            "Spa",
            "VR_Deck",
            "Total_Spending",
            "Cabin_Num",
            "Passenger_Group_ID",
        ]

    cols_to_scale = [col for col in cols_to_scale if col in df.columns]

    if train_scaler is None:
        train_scaler = StandardScaler().fit(df[cols_to_scale])

    df_scaled = df.copy()
    df_scaled[cols_to_scale] = train_scaler.transform(df[cols_to_scale])

    return df_scaled, train_scaler


def preprocess_data(df: pd.DataFrame, train_stats_path: Path) -> pd.DataFrame:
    with open(train_stats_path, "rb") as f:
        train_stats = pickle.load(f)

    df = create_features(df)
    df = drop_rename_change_dtypes(df)
    df, _ = fill_missing_values(df, train_stats)
    df = encode_features(df, dummies=False, cols_to_encode=["None"])

    return df
