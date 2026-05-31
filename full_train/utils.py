import mir_eval
import numpy as np
from collections import defaultdict


class ChordMetrics:
    def __init__(self, inv=False):
        self.score_metrics = ["root", "thirds", "triads", "sevenths", "tetrads", "majmin", "mirex"]
        if inv:
            self.score_metrics += ["thirds_inv", "triads_inv", "sevenths_inv", "tetrads_inv", "majmin_inv"]
        self.score_list_dict = defaultdict(list)
        self.average_score = defaultdict(float)
        self.length_list = list()

        self.score_dict = defaultdict(dict)

    def select_func(self, metric):
        if metric == "root":
            func = mir_eval.chord.root
        elif metric == "thirds":
            func = mir_eval.chord.thirds
        elif metric == "triads":
            func = mir_eval.chord.triads
        elif metric == "sevenths":
            func = mir_eval.chord.sevenths
        elif metric == "tetrads":
            func = mir_eval.chord.tetrads
        elif metric == "majmin":
            func = mir_eval.chord.majmin
        elif metric == "thirds_inv":
            func = mir_eval.chord.thirds_inv
        elif metric == "triads_inv":
            func = mir_eval.chord.triads_inv
        elif metric == "sevenths_inv":
            func = mir_eval.chord.sevenths_inv
        elif metric == "tetrads_inv":
            func = mir_eval.chord.tetrads_inv
        elif metric == "majmin_inv":
            func = mir_eval.chord.majmin_inv
        elif metric == "mirex":
            func = mir_eval.chord.mirex
        return func

    def compute_scores(self, gt_path, est_path, **args):
        (ref_intervals, ref_labels) = mir_eval.io.load_labeled_intervals(gt_path)
        ref_labels = chord_error_modify(ref_labels)
        (est_intervals, est_labels) = mir_eval.io.load_labeled_intervals(est_path)
        est_intervals, est_labels = mir_eval.util.adjust_intervals(
            est_intervals,
            est_labels,
            ref_intervals.min(),
            ref_intervals.max(),
            mir_eval.chord.NO_CHORD,
            mir_eval.chord.NO_CHORD,
        )
        (intervals, ref_labels, est_labels) = mir_eval.util.merge_labeled_intervals(
            ref_intervals, ref_labels, est_intervals, est_labels
        )
        durations = mir_eval.util.intervals_to_durations(intervals)
        for metric in self.score_metrics:
            score_func = self.select_func(metric)
            comparisons = score_func(ref_labels, est_labels)
            score = mir_eval.chord.weighted_accuracy(comparisons, durations)
            self.score_list_dict[metric].append(score)
            self.score_dict[gt_path][metric] = score

    def compute_average_score_with_length(self):
        length_list = self.length_list / np.sum(self.length_list)
        for m in self.score_metrics:
            self.average_score[m] = np.sum(np.multiply(self.score_list_dict[m], length_list))

    def compute_average_score(self):
        for m in self.score_metrics:
            self.average_score[m] = np.mean(self.score_list_dict[m])


