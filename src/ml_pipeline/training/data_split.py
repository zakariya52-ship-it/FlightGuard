def split_data(df):

    train = df.filter(df.Year < 2008)

    test = df.filter(df.Year == 2008)

    return train, test