import torch
from torchmetrics import Accuracy
from torchmetrics.classification import MulticlassAccuracy

def get_metric(metric_name, **kwargs):
    if kwargs.get("task"):
        if "_with_ignore_" in metric_name:
            ignore_index = eval(metric_name.split("_")[-1])
            metric_name = metric_name[:metric_name.index("_with")]
        else:
            ignore_index = kwargs.get("ignore_index")

        if "_in_" in metric_name:
            indexs = metric_name.split("_")[-1]
            start, end = indexs.split("-")
            metric_name = metric_name[:metric_name.index("_in_")]
        else:
            start = kwargs.get("start")
            end = kwargs.get("end")

        kwargs.pop("task")
        if ignore_index:
            return AccuracyIgnore(ignore_index=ignore_index, **kwargs)
        elif start and end:
            return AccuracyIn(start=eval(start), end=eval(end), **kwargs)
        else:
            return Accuracy(**kwargs)

    else:
        raise RuntimeError("%s is not implemented yet" % metric_name)


class MusicAccuracy(MulticlassAccuracy):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.add_state("correct", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def _make_mask(self, predicted, target):
        return predicted, target

    def update(self, out: torch.FloatTensor, target: torch.FloatTensor):
        predicted = out.argmax(dim=1)
        predicted, target = self._make_mask(predicted, target)

        self.correct += torch.sum(predicted == target)
        self.total += target.numel()

    def compute(self):
        return self.correct.float() / self.total
    
class AccuracyIgnore(MusicAccuracy):
    def __init__(self, ignore_index: int, **kwargs):
        super().__init__(**kwargs)
        self.ignore_index = ignore_index

    def _make_mask(self, predicted, target):
        mask = target != self.ignore_index
        mask &= predicted != self.ignore_index
        return predicted[mask], target[mask]


class AccuracyIn(MusicAccuracy):
    def __init__(self, start: int, end: int, **kwargs):
        super().__init__(**kwargs)
        self.start = start
        self.end = end

    def _make_mask(self, predicted, target):
        mask = (target >= self.start) * (target <= self.end)
        return predicted[mask], target[mask]
