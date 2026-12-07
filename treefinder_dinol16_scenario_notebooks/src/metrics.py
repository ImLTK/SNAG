"""TreeFinder dead-tree metrics from dataset-wide valid-pixel confusion counts."""
from dataclasses import dataclass


@dataclass
class Confusion:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def add(self, prediction, target, valid):
        p = prediction.bool()[valid.bool()]
        t = target.bool()[valid.bool()]
        self.tp += int((p & t).sum())
        self.fp += int((p & ~t).sum())
        self.fn += int((~p & t).sum())
        self.tn += int((~p & ~t).sum())

    def compute(self):
        def ratio(a, b):
            return a / b if b else 0.0
        return {
            "precision": ratio(self.tp, self.tp + self.fp),
            "recall": ratio(self.tp, self.tp + self.fn),
            "f1": ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn),
            "iou": ratio(self.tp, self.tp + self.fp + self.fn),
            "accuracy": ratio(self.tp + self.tn, self.tp + self.fp + self.fn + self.tn),
            "counts": {"tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn},
        }
