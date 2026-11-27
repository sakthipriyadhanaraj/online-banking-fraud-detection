"""Serializable decision rule for a fitted binary scikit-learn pipeline."""


class FraudDecision:
    def __init__(self, pipeline, threshold):
        self.pipeline = pipeline
        self.threshold = threshold

    def predict(self, frame):
        scores = self.pipeline.predict_proba(frame)[:, list(self.pipeline.classes_).index(1)]
        return (scores >= self.threshold).astype(int)
