def clean_dataframe(df):
    df = df.dropna(subset=['source', 'translation'])
    df = df.drop_duplicates()
    return df