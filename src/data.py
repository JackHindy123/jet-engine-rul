import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

COLUMNS = (["unit", "cycle", "setting_1", "setting_2", "setting_3"]
           + [f"sensor_{i}" for i in range(1, 22)])
SENSORS = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_8",
           "sensor_9", "sensor_11", "sensor_12", "sensor_13", "sensor_14",
           "sensor_15", "sensor_17", "sensor_20", "sensor_21"]

def load_cmapss(path):
    """Load a C-MAPSS text file into a DataFrame"""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    return df

def add_rul(df, max_rul=None):
    """Add a column 'RUL' with the number of cycles left before failure."""
    df = df.copy()
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    if max_rul is not None:
        df["RUL"] = df["RUL"].clip(upper=max_rul)
    return df

def split_by_engine(df, val_fraction=0.2, seed=42):
    """Split into train and validation sets by whole engines, not rows."""
    units = df["unit"].unique() #gets the list of unique engine units (so 100 units from 1 to 100)
    rng = np.random.default_rng(seed) #random number generator fixed by the seed
    rng.shuffle(units) 
    n_val = int(len(units) * val_fraction)
    val_units = units[:n_val]
    val_df = df[df["unit"].isin(val_units)]
    train_df = df[~df["unit"].isin(val_units)]
    return train_df, val_df

    
def normalize(train_df, val_df):
    """Scale the sensors to 0-1, learning the min and max from training engines only."""
    train_df = train_df.copy()
    val_df = val_df.copy()
    scaler = MinMaxScaler()
    train_df[SENSORS] = scaler.fit_transform(train_df[SENSORS])
    val_df[SENSORS] = scaler.transform(val_df[SENSORS])
    return train_df, val_df, scaler 


