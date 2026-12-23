
from pathlib import Path

import yaml
from pyspark.sql import DataFrame, SparkSession


def load_data_config(config_path: str = "/configs/data_config.yaml") -> dict:
    """Load the data configuration from YAML."""
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def read_flights(
    spark: SparkSession,
    year: int,
    config_path: str = "/configs/data_config.yaml",
) -> DataFrame:
    """Read one year's compressed flight CSV file."""

    config = load_data_config(config_path)

    raw_dir = config["paths"]["raw_dir"]
    selected_columns = config["selected_columns"]

    files = sorted(Path(raw_dir).glob(f"{year}.csv.bz2"))

    if not files:
        raise FileNotFoundError(
            f"No CSV file found for year {year} in {raw_dir}"
        )

    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv([str(file) for file in files])
    )

    missing_columns = [
        column for column in selected_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    return df.select(*selected_columns)
