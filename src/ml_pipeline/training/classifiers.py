from pyspark.ml.classification import DecisionTreeClassifier


def create_decision_tree():

    dt = DecisionTreeClassifier(
        labelCol="label",
        featuresCol="features_tree",
        maxDepth=10,
        minInstancesPerNode=20,
        seed=42
    )

    return dt