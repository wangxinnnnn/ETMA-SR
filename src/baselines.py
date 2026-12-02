"""Paper comparison rules: 23 recomputable scores and 3 archived-selection adapters."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from .etma_sr import rank_anchor, validate_config
from .metrics import class_iou

ARCHIVED_METHODS = ("EventRank", "LOEO-Vote", "Plateau5")
XBD_METHODS = ("Pooled", "EventMacro", "EventRisk", "MeanMinusSD", "Within0.5", "Rank-Anchor")


def source_fingerprint(source):
    h = hashlib.sha256()
    h.update(json.dumps(source.events, separators=(",", ":")).encode("utf-8"))
    h.update(np.asarray(source.updates,dtype="<i8").tobytes())
    for a in (source.clean,source.augmented,source.clean_iou,source.augmented_iou,
              source.confusion,source.augmented_confusion):
        h.update(np.asarray(a,dtype="<f8").tobytes())
    return h.hexdigest()


def load_archived_selections(path, source):
    """Replay the three paper-designated archived rules for the identical input only."""
    records = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if records.get("schema") != "etma-sr-archived-baselines-v1":
        raise ValueError("Unexpected archived-selection schema")
    fp = source_fingerprint(source)
    matches = [r for r in records["runs"] if r["source_fingerprint"] == fp]
    if len(matches) != 1:
        raise ValueError("Need exactly one archived record for this source trajectory")
    selected = matches[0]["selections"]
    if set(selected) != set(ARCHIVED_METHODS):
        raise ValueError("Archived record must contain precisely the three archived rules")
    if any(type(u) is not int or u not in source.updates for u in selected.values()):
        raise ValueError("Archived selections are not valid checkpoint updates")
    return selected


def _minmax(values):
    span = np.ptp(values)
    return np.ones_like(values) if span == 0 else (values-values.min())/span


def baseline_scores(source, config=None):
    """Compute the 23 rules defined directly from cached source statistics."""
    cfg = validate_config(config)
    clean,aug,ciou = source.clean,source.augmented,source.clean_iou
    n,k = clean.shape
    pooled = class_iou(source.confusion.sum(axis=1)).mean(axis=1)
    mean,sd = clean.mean(axis=1),clean.std(axis=1,ddof=0)
    sample_sd = clean.std(axis=1,ddof=1)
    amean,asd = aug.mean(axis=1),aug.std(axis=1,ddof=0)
    tail_n = cfg["tail_events"]
    worst = np.sort(clean,axis=1)[:,:tail_n].mean(axis=1)
    aworst = np.sort(aug,axis=1)[:,:tail_n].mean(axis=1)
    median = np.median(clean,axis=1)
    mad = np.median(np.abs(clean-median[:,None]),axis=1)
    shift = np.minimum(clean,aug)
    class_variability = np.std(ciou,axis=1,ddof=0).mean(axis=1)
    principled = (.50*_minmax(mean)+.25*_minmax(-sd)
                  +.15*_minmax(ciou[:,:,1:].mean(axis=(1,2)))+.10*_minmax(-class_variability))
    clusters = [int(hashlib.sha256(e.encode("utf-8")).hexdigest(),16)%3 for e in source.events]
    group_means = [clean[:,np.asarray(clusters)==i].mean(axis=1) for i in range(3) if i in clusters]
    rolling = np.full(n,np.nan)
    for i in range(4,n):
        rolling[i] = pooled[i-4:i+1].mean()
    anchor_update,anchor_score,_ = rank_anchor(source,cfg)
    # A 0/1 feasibility score encodes Within0.5 and Last; earliest argmax resolves ties.
    within = (mean >= mean.max()-.5).astype(float)
    last = np.zeros(n); last[-1] = 1.
    return {
        "Pooled":pooled,"EventMacro":mean,"WorstClass":ciou.mean(axis=1).min(axis=1),
        "EventRisk":mean-cfg["anchor_event_risk_penalty"]*sd,
        "MeanMinusSD":mean-sample_sd,"Mean-1.645SE":mean-1.645*sample_sd/np.sqrt(k),
        "CVaR-Clean":worst,"QRM-Clean":np.quantile(clean,.1,axis=1,method="linear"),
        "MAD-Proxy":median-mad,"PrincipledProxy":principled,
        "ClusterVal-Proxy":np.min(group_means,axis=0),
        "AugVal":amean,"Aug-Risk":amean-cfg["anchor_event_risk_penalty"]*asd,
        "CVaR-Aug":aworst,"Aug-Median":np.median(aug,axis=1),"CleanAug":(mean+amean)/2,
        "QRM-Aug":np.quantile(aug,.1,axis=1,method="linear"),"Shift-Mean":shift.mean(axis=1),
        "Shift-Tail":np.sort(shift,axis=1)[:,:tail_n].mean(axis=1),
        "Rolling5":rolling,"Last":last,"Within0.5":within,"Rank-Anchor":anchor_score,
    }


def select_baselines(source, config=None, archived=None, methods=None):
    scores = baseline_scores(source,config)
    requested = list(scores) if methods is None else list(methods)
    if archived is not None and methods is None:
        requested += list(ARCHIVED_METHODS)
    results = {}
    for name in requested:
        if name in scores:
            score = scores[name]
            finite = np.flatnonzero(np.isfinite(score))
            if not len(finite):
                raise ValueError(f"No eligible score for {name}")
            i = int(finite[np.argmax(score[finite])])
            results[name] = {"selected_update":int(source.updates[i]),"mode":"recomputed"}
        elif name in ARCHIVED_METHODS:
            if archived is None or name not in archived:
                raise ValueError(f"{name} requires its archived source-selected checkpoint")
            if archived[name] not in source.updates:
                raise ValueError(f"Archived {name} update is not in this trajectory")
            results[name] = {"selected_update":int(archived[name]),"mode":"archived-replay"}
        else:
            raise ValueError(f"Unknown baseline: {name}")
    return results
