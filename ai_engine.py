"""Explainable priority model with optional learning from user-labelled examples."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier

RATING_WEIGHT = 30
LEVELS = {0: "Низкий", 1: "Средний", 2: "Высокий"}

def train_model(feedback):
    """Train on rule-based examples plus the ratings this user gave.

    Ratings are repeated so that a handful of them can outweigh the synthetic
    examples nearby without wiping out everything the model knows elsewhere.
    """
    rng = np.random.default_rng(42)
    days = rng.integers(-5, 61, 1800)
    difficulty = rng.integers(1, 6, 1800)
    hours = rng.uniform(.5, 15, 1800)
    urgency = np.where(days <= 0, 55, np.where(days <= 2, 45,
                np.where(days <= 7, 30, np.where(days <= 14, 15, 0))))
    score = urgency + difficulty * 7 + np.minimum(hours, 12) * 2
    y = np.where(score >= 73, 2, np.where(score >= 47, 1, 0))
    X = np.column_stack((days, difficulty, hours))
    if feedback:
        X = np.vstack([X, np.repeat([x["features"] for x in feedback], RATING_WEIGHT, axis=0)])
        y = np.concatenate([y, np.repeat([x["label"] for x in feedback], RATING_WEIGHT)])
    model = RandomForestClassifier(n_estimators=120, max_depth=9,
                                   min_samples_leaf=2, random_state=42)
    model.fit(X, y)
    return model

def clean_feedback(data):
    """Keep only well-formed ratings from browser storage."""
    result = []
    for x in data if isinstance(data, list) else []:
        try:
            if x["label"] in (0, 1, 2) and len(x["features"]) == 3:
                result.append({"task_id": str(x.get("task_id", "")),
                               "features": [float(v) for v in x["features"]], "label": int(x["label"])})
        except (TypeError, KeyError, ValueError, AttributeError):
            continue
    return result

def explain_many(model, rows):
    """Explain all tasks with one model call: the forest costs the same for 1 or 40 rows."""
    if not rows:
        return []
    return [_explain(probs, row) for probs, row in zip(model.predict_proba(rows), rows)]

def _explain(probs, features):
    days = features[0]
    prediction = int(np.argmax(probs))
    # Overdue tasks are promoted by a transparent business rule.
    if days < 0:
        prediction = 2
    contributions = []
    if days < 0:
        contributions.append("дедлайн уже прошёл")
    elif days <= 2:
        contributions.append("дедлайн очень близко")
    elif days <= 7:
        contributions.append("дедлайн в течение недели")
    if features[1] >= 4:
        contributions.append("высокая сложность")
    if features[2] >= 5:
        contributions.append("много часов работы")
    if not contributions:
        contributions.append("срок, сложность и объём работы")
    return prediction, float(max(probs)), ", ".join(contributions)
