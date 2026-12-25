from pyspark.ml.evaluation import MulticlassClassificationEvaluator


def evaluate_model(predictions):

    metrics = {}

    for metric in ["accuracy", "weightedPrecision",
                   "weightedRecall", "f1"]:

        evaluator = MulticlassClassificationEvaluator(
            labelCol="label",
            predictionCol="prediction",
            metricName=metric
        )

        metrics[metric] = evaluator.evaluate(predictions)

    return metrics
