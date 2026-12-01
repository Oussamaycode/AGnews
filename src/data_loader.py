import pandas as pd
from datasets import load_dataset

LABEL_NAMES = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}


def load_ag_news():
  
    try:
        ds = load_dataset("fancyzhx/ag_news")
    except Exception:
        ds = load_dataset("ag_news")

    train_df = ds["train"].to_pandas()
    test_df = ds["test"].to_pandas()
    for df in (train_df, test_df):
        df["label_name"] = df["label"].map(LABEL_NAMES)
    return train_df, test_df
