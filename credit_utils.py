import pandas as pd

def clean_df(X):
    # Recode undocumented category codes (EDUCATION 0,5,6 -> 4 others; MARRIAGE 0 -> 3 others)
    X = X.copy()
    X["EDUCATION"] = X["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    X["MARRIAGE"] = X["MARRIAGE"].replace({0: 3})
    return X
