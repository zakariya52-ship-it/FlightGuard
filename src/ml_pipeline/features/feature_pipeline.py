from pyspark.ml import Pipeline

from ml_pipeline.features.numerical import create_numerical_features
from ml_pipeline.features.categorical import create_categorical_stages
from ml_pipeline.features.feature_builder import create_feature_assembler


def build_feature_pipeline():

    categorical_stages = create_categorical_stages()

    assembler = create_feature_assembler()

    stages = categorical_stages + [assembler]

    pipeline = Pipeline(stages=stages)

    return pipeline