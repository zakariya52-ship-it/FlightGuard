def train_model(model, train_df):

    trained_model = model.fit(train_df)

    return trained_model