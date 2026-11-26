import os
import kagglehub
import numpy as np
import pandas as pd


DATASET = "harishedison/jena-weather-dataset"
CSV_FILE = "WeatherJena.csv"

# Lowest realistic pressure (mbar), lower values are sensor glitches
P_MIN = 930

# Folder for the processed data: <project>/data/processed
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(PROJECT_DIR, "data", "processed")


def load_raw_data():
    # Download and load the dataset, with the dates as index

    path = kagglehub.dataset_download(DATASET)
    csv_path = os.path.join(path, CSV_FILE)

    df = pd.read_csv(csv_path)

    # Dates are written as day.month.year
    df["Date Time"] = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S")
    df = df.set_index("Date Time")

    return df


def clean_data(df):
    # Sort by time, remove duplicate timestamps and mark -9999 as missing

    df = df.sort_index(kind="stable")
    df = df[~df.index.duplicated(keep="first")]
    df = df.replace(-9999, np.nan)

    return df


def select_features(df):
    # Keep the 7 chosen features and turn the wind into an x/y vector

    # "�" is a broken character in the original file
    df = df[["T (degC)", "p (mbar)", "rh (%)", "wv (m/s)", "wd (deg)", "SWDR (W/m�)", "rain (mm)"]]
    df = df.rename(columns={"SWDR (W/m�)": "SWDR (W/m2)"})

    # cos and sin need the angle in radians
    wd_rad = np.deg2rad(df["wd (deg)"])
    df["wx (m/s)"] = df["wv (m/s)"] * np.cos(wd_rad)
    df["wy (m/s)"] = df["wv (m/s)"] * np.sin(wd_rad)
    df = df.drop(columns=["wv (m/s)", "wd (deg)"])

    return df


def remove_outliers(df):
    # Mark impossible pressure values as missing

    df.loc[df["p (mbar)"] < P_MIN, "p (mbar)"] = np.nan

    return df


def resample_hourly(df):
    # Average the 10-minute values into hourly values

    return df.resample("1h").mean()


def fill_missing(df):
    # Fill the empty hours with linear interpolation

    return df.interpolate()


def add_time_features(df):
    # Add hour of day and day of year as sine/cosine

    hour = df.index.hour
    day = df.index.dayofyear

    df["hour sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour cos"] = np.cos(2 * np.pi * hour / 24)
    df["day sin"] = np.sin(2 * np.pi * day / 365.25)
    df["day cos"] = np.cos(2 * np.pi * day / 365.25)

    return df


def split_by_time(df):
    # Split by years: train 2010-2018, val 2019-2020, test 2021-2022

    train = df.loc["2010":"2018"]
    val = df.loc["2019":"2020"]
    test = df.loc["2021":"2022"]

    return train, val, test


def scale_data(train, val, test):
    # Z-score scaling with the mean and std of the training data only

    mean = train.mean()
    std = train.std()

    train_scaled = (train - mean) / std
    val_scaled = (val - mean) / std
    test_scaled = (test - mean) / std

    return train_scaled, val_scaled, test_scaled, mean, std


def save_data(train, val, test, mean, std):
    # Save the scaled data and the scaling values as CSV files

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    train.to_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    val.to_csv(os.path.join(PROCESSED_DIR, "val.csv"))
    test.to_csv(os.path.join(PROCESSED_DIR, "test.csv"))

    scaling = pd.DataFrame({"mean": mean, "std": std})
    scaling.to_csv(os.path.join(PROCESSED_DIR, "scaling.csv"))


def load_processed_data():
    # Load the saved data and the scaling values

    train = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"), index_col=0, parse_dates=True)
    val = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"), index_col=0, parse_dates=True)
    test = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"), index_col=0, parse_dates=True)

    scaling = pd.read_csv(os.path.join(PROCESSED_DIR, "scaling.csv"), index_col=0)
    mean = scaling["mean"]
    std = scaling["std"]

    return train, val, test, mean, std
