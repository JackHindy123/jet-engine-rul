import pandas as pd

COLUMNS = (["unit", "cycle", "setting_1", "setting_2", "setting_3"]
           + [f"sensor_{i}" for i in range(1, 22)])

def load_cmapss(path):
    """Load a C-MAPSS text file into a DataFrame"""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    return df
def add_rul(df):
    """Add a column 'RUL' with the number of cycles left before failure."""
    df = df.copy()
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    return df