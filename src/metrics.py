import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def summary(y, p):
    out = {"accuracy": accuracy_score(y, p)}
    for avg in ("macro", "weighted"):
        pr, rc, f1, _ = precision_recall_fscore_support(y, p, average=avg, zero_division=0)
        out.update({f"precision_{avg}": pr, f"recall_{avg}": rc, f"f1_{avg}": f1})
    return {k: round(float(v), 4) for k, v in out.items()}
