from pyspark.ml.feature import VectorAssembler

from ml_pipeline.features.numerical import NUMERIC_COLS
from ml_pipeline.features.categorical import CATEGORICAL_COLS


def create_feature_assembler():

    assembler = VectorAssembler(
        inputCols=NUMERIC_COLS + [
            col + "_vec" for col in CATEGORICAL_COLS
        ],
        outputCol="features_tree",
        handleInvalid="keep"
    )

    return assembler