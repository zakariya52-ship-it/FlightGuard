from pyspark.ml.feature import StringIndexer, OneHotEncoder


def create_categorical_stages():

    categorical_cols = [
        "UniqueCarrier",
        "Origin",
        "Dest"
    ]

    indexers = [
        StringIndexer(
            inputCol=col,
            outputCol=col + "_index",
            handleInvalid="keep"
        )
        for col in categorical_cols
    ]

    encoder = OneHotEncoder(
        inputCols=[
            "UniqueCarrier_index",
            "Origin_index",
            "Dest_index"
        ],
        outputCols=[
            "UniqueCarrier_vec",
            "Origin_vec",
            "Dest_vec"
        ]  ,      handleInvalid="keep"
    )

    return indexers + [encoder]


CATEGORICAL_COLS = [
    "UniqueCarrier",
    "Origin",
    "Dest"
]