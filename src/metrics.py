"""Four-class damage metrics (%), and retrospective selection regret (pp)."""
from __future__ import annotations
import numpy as np

CLASS_NAMES = ("background", "intact", "damaged", "destroyed")


def class_iou(confusion):
    """Rows=true labels; columns=predictions. A zero union gives IoU=0."""
    cm = np.asarray(confusion,dtype=float)
    if cm.ndim < 2 or cm.shape[-2:] != (4,4) or not np.isfinite(cm).all() or np.any(cm<0):
        raise ValueError("Expected finite nonnegative [...,4,4] confusion counts")
    if not np.array_equal(cm,np.floor(cm)):
        raise ValueError("Confusion counts must be integers")
    diagonal = np.diagonal(cm,axis1=-2,axis2=-1)
    union = cm.sum(axis=-1)+cm.sum(axis=-2)-diagonal
    return 100*np.divide(diagonal,union,out=np.zeros_like(diagonal),where=union>0)


def metrics_from_confusion(confusion):
    """Compute metrics per matrix; this function does not pool separate events."""
    iou = class_iou(confusion)
    return {"class_iou":iou,"miou":iou.mean(axis=-1),"rare_iou":iou[...,2:4].mean(axis=-1),
            "building_miou":iou[...,1:4].mean(axis=-1)}


def selection_regret(target_miou, selected_index):
    """Retrospective oracle gap on one saved trajectory; never a selection input."""
    q = np.asarray(target_miou,dtype=float)
    if q.ndim != 1 or not len(q) or not np.isfinite(q).all() or np.any((q<0)|(q>100)):
        raise ValueError("Expected finite target mIoU trajectory in percent")
    if type(selected_index) is not int or not 0 <= selected_index < len(q):
        raise ValueError("Invalid selected index")
    return float(q.max()-q[selected_index])


def summarize_regret(regret_by_run_event):
    """Equal-sized [runs,events]: average run mean and average run worst event.

    The manuscript's Worst Regret is not the single largest value across all runs.
    """
    r = np.asarray(regret_by_run_event,dtype=float)
    if r.ndim != 2 or min(r.shape)<1 or not np.isfinite(r).all() or np.any(r<0):
        raise ValueError("Expected nonnegative finite [runs,events] regret array")
    return {"mean_regret":float(r.mean(axis=1).mean()),
            "worst_regret":float(r.max(axis=1).mean()),
            "absolute_worst_regret":float(r.max())}


def evaluate_target_trace(trace, selected_update):
    """Evaluate an already-locked choice against a separate target CM trajectory."""
    if not trace:
        raise ValueError("Empty target trace")
    updates = [int(r["update"]) for r in trace]
    if len(set(updates)) != len(updates) or selected_update not in updates:
        raise ValueError("Duplicate target updates or selected update absent")
    cm = np.asarray([r["target_confusion_matrix"] for r in trace],dtype=float)
    totals = cm.sum(axis=-1)
    if not np.array_equal(totals,np.broadcast_to(totals[0],totals.shape)):
        raise ValueError("Target GT support changes across checkpoints")
    m = metrics_from_confusion(cm)
    i = updates.index(selected_update)
    return {"selected_update":int(selected_update),"miou":float(m["miou"][i]),
            "rare_iou":float(m["rare_iou"][i]),"class_iou":m["class_iou"][i].tolist(),
            "oracle_miou":float(m["miou"].max()),"regret":selection_regret(m["miou"],i)}
