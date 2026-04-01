"""
data_loader.py
Loads and preprocesses the ASSET and TurkCorpus datasets from HuggingFace.
"""

import pandas as pd


def expand_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expands a dataset so each complex sentence is paired with one simplification.
    Used to create (original, simplification) training pairs from multi-reference data.

    Args:
        df: DataFrame with 'original' and 'simplifications' columns.

    Returns:
        Expanded DataFrame with one row per (original, simplification) pair.
    """
    new_rows = []
    df = df.rename(columns={"simplifications": "simplification"})
    for _, row in df.iterrows():
        for simplified in row["simplification"]:
            new_rows.append({"original": row["original"], "simplification": simplified})
    return pd.DataFrame(new_rows)


def load_asset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads the ASSET dataset from HuggingFace.
    - Validation split (2000 samples): used as training data, expanded to (orig, simp) pairs.
    - Test split (359 samples): kept with all 10 references for evaluation.

    Paper: Alva-Manchego et al. (2020) https://aclanthology.org/2020.acl-main.424/

    Returns:
        (df_train, df_test) tuple.
    """
    base_url = "hf://datasets/facebook/asset/"
    df_train = pd.read_parquet(base_url + "simplification/validation-00000-of-00001.parquet")
    df_train = expand_data(df_train)

    df_test = pd.read_parquet(base_url + "simplification/test-00000-of-00001.parquet")

    print(f"ASSET | Train: {len(df_train)} pairs | Test: {len(df_test)} sentences")
    return df_train, df_test


def load_turkcorpus() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads the TurkCorpus dataset from HuggingFace.
    - First 2000 samples: training data, expanded to (orig, simp) pairs.
    - Remaining 359 samples: kept with all 8 references for evaluation.

    Paper: Xu et al. (2016) https://aclanthology.org/Q16-1029/

    Returns:
        (df_train, df_test) tuple.
    """
    data = pd.read_parquet("hf://datasets/turk/simplification/")
    df_train = expand_data(data[:2000])
    df_test = data[2000:].reset_index(drop=True)

    print(f"TurkCorpus | Train: {len(df_train)} pairs | Test: {len(df_test)} sentences")
    return df_train, df_test


if __name__ == "__main__":
    print("Loading ASSET...")
    train, test = load_asset()
    print(train.head(2))
    print(test.head(2))