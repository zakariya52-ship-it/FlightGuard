
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, trim, upper, when

from ml_pipeline.ingestion.flight_reader import load_data_config


def clean_flights(
    df: DataFrame,
    config_path: str = "/configs/data_config.yaml",
) -> DataFrame:
    """
    Clean flight data using the project configuration.
    """
    config = load_data_config(config_path)

    # 1. Convert textual NA values in ArrDelay to NULL
    df = df.withColumn(
        "ArrDelay",
        when(
            upper(trim(col("ArrDelay"))) == "NA",
            None
        ).otherwise(col("ArrDelay"))
    )

    # 2. Remove duplicates
    deduplication_key = config["deduplication_key"]
    df = df.dropDuplicates(deduplication_key)

    # 3. Remove rows with missing values
    dropna_subset = config["dropna_subset"]
    df = df.dropna(subset=dropna_subset)

    # 4. Apply outlier filters
    outlier_filters = config["outlier_filters"]
    for column, limits in outlier_filters.items():
        minimum, maximum = limits
        df = df.filter(
            (col(column) >= minimum) & (col(column) <= maximum)
        )

    return df
