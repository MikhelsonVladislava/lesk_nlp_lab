import pandas as pd

def get_corpus(filename: str) -> pd.DataFrame:
    df = pd.read_csv(filename, sep="\t", dtype=str, quoting=3, on_bad_lines="warn")
    return df