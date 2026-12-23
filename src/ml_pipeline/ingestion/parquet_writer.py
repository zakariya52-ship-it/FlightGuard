from pyspark.sql import DataFrame


def write_parquet(
    df: DataFrame,
    output_path: str,
    mode: str = "overwrite",
    partition_by: str = "Year",
) -> None:
    """
    Save cleaned flight data in Parquet format.
    """

    writer = df.write.mode(mode)

    if partition_by in df.columns:
        writer = writer.partitionBy(partition_by)

    writer.parquet(output_path)

    print(f"Parquet data saved to: {output_path}")