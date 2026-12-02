"""ETMA-SR: source-only checkpoint selection from cached validation statistics.

All IoU and mIoU inputs use percent (0--100). Temporal indices are zero-based.
No model, image, or target-label input is needed. See README.md for provenance.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

ROLES = ("E", "T", "M", "A")
DEFAULT_CONFIG = {
    "checkpoint_count": 100, "checkpoint_interval": 500,
    "minimum_segment_length": 3, "maturity_alpha": 0.45,
    "anchor_event_risk_penalty": 0.5, "critical_rank_quantile": 0.25,
    "tail_events": 4, "smooth_width": 5,
    "vote_lookback": 5, "vote_lookahead": 10,
    "local_half_window": 10, "trend_half_window": 25,
    "vote_offset": 0.5, "damaged_tolerance_pp": 1.0,
    "paired_gain_se_multiplier": 3.0, "risk_numerical_epsilon": 1e-10,
    "missing_critical_policy": "exclude-unsupported", "invalid_stage_policy": "error",
}


def load_config(path=None):
    """config.yaml uses JSON syntax, a YAML 1.2 subset, to avoid a YAML dependency."""
    supplied = {} if path is None else json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return validate_config(supplied)


def validate_config(supplied=None):
    cfg = dict(DEFAULT_CONFIG)
    if supplied:
        unknown = set(supplied) - set(cfg)
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        cfg.update(supplied)
    integer_keys = ("checkpoint_count", "checkpoint_interval", "minimum_segment_length",
                    "tail_events", "smooth_width", "vote_lookback", "vote_lookahead",
                    "local_half_window", "trend_half_window")
    for key in integer_keys:
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["minimum_segment_length"] < 3:
        raise ValueError("Each linear segment must retain a residual degree of freedom")
    if cfg["checkpoint_count"] < 3 * cfg["minimum_segment_length"]:
        raise ValueError("Too few checkpoints for three segments")
    if cfg["smooth_width"] % 2 != 1:
        raise ValueError("smooth_width must be odd")
    for key in ("anchor_event_risk_penalty", "vote_offset", "damaged_tolerance_pp",
                "paired_gain_se_multiplier", "risk_numerical_epsilon"):
        if not np.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"Invalid nonnegative parameter: {key}")
    if not 0 < cfg["maturity_alpha"] < 1 or not 0 <= cfg["critical_rank_quantile"] <= 1:
        raise ValueError("Invalid maturity alpha or quantile")
    if cfg["missing_critical_policy"] not in ("error", "exclude-unsupported"):
        raise ValueError("Unknown missing-critical policy")
    if cfg["invalid_stage_policy"] != "error":
        raise ValueError("This release exposes invalid stages rather than adding a new fallback")
    return cfg


def _iou_percent(cm):
    d = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(axis=-1) + cm.sum(axis=-2) - d
    return 100 * np.divide(d, union, out=np.zeros_like(d, dtype=float), where=union > 0)


@dataclass(frozen=True)
class SourceTrajectory:
    updates: np.ndarray
    events: tuple[str, ...]
    clean: np.ndarray
    augmented: np.ndarray
    clean_iou: np.ndarray
    augmented_iou: np.ndarray
    confusion: np.ndarray
    augmented_confusion: np.ndarray
    metadata: dict

    @classmethod
    def from_dict(cls, value, config=None):
        cfg = validate_config(config)
        fields = {"schema", "metric_units", "metadata", "updates", "events", "clean_miou",
                  "augmented_miou", "clean_iou", "augmented_iou", "clean_confusion", "augmented_confusion"}
        if set(value) != fields:
            raise ValueError(f"Unexpected/missing source fields: {sorted(set(value) ^ fields)}")
        if value["schema"] != "etma-sr-source-v1" or value["metric_units"] != "percent":
            raise ValueError("Expected etma-sr-source-v1 with percent metrics")
        n, k = cfg["checkpoint_count"], len(value["events"])
        raw_updates = np.asarray(value["updates"], dtype=float)
        expected = np.arange(1, n + 1) * cfg["checkpoint_interval"]
        if raw_updates.shape != (n,) or not np.array_equal(raw_updates, expected):
            raise ValueError("Updates must match the complete configured checkpoint grid")
        events = tuple(value["events"])
        if k < max(4, cfg["tail_events"]) or any(not isinstance(e, str) for e in events) or len(set(events)) != k:
            raise ValueError("Need distinct source event names and enough events for the fixed tail")
        arrays = [np.asarray(value[key], dtype=float) for key in
                  ("clean_miou", "augmented_miou", "clean_iou", "augmented_iou", "clean_confusion", "augmented_confusion")]
        shapes = [(n,k), (n,k), (n,k,4), (n,k,4), (n,k,4,4), (n,k,4,4)]
        for a, shape in zip(arrays, shapes):
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Expected finite array with shape {shape}")
        clean, augmented, ciou, aiou, cm, acm = arrays
        for matrix, iou, miou in ((cm,ciou,clean), (acm,aiou,augmented)):
            if np.any(matrix < 0) or not np.array_equal(matrix, np.floor(matrix)):
                raise ValueError("Confusion counts must be nonnegative integers")
            if np.any(matrix.sum(axis=(-2,-1)) <= 0):
                raise ValueError("Each source event must have valid pixels")
            if not np.allclose(_iou_percent(matrix), iou, rtol=0, atol=1e-8):
                raise ValueError("Class IoU is inconsistent with confusion counts")
            if not np.allclose(iou.mean(axis=-1), miou, rtol=0, atol=1e-8):
                raise ValueError("mIoU is inconsistent with class IoU")
        counts = cm.sum(axis=-1)
        if not np.array_equal(counts, np.broadcast_to(counts[0], counts.shape)) or not np.array_equal(counts, acm.sum(axis=-1)):
            raise ValueError("GT support must be fixed over checkpoints and views")
        metadata = value["metadata"]
        if not isinstance(metadata, dict) or set(metadata) - {"dataset", "model", "seed", "held_out_event", "description"}:
            raise ValueError("Metadata accepts run identifiers, not target scores")
        for a in arrays:
            a.setflags(write=False)
        return cls(raw_updates.astype(int), events, *arrays, metadata)


def load_source(path, config=None):
    return SourceTrajectory.from_dict(json.loads(Path(path).read_text(encoding="utf-8-sig")), config)


def percentile_ranks(values):
    """Average exact-tie percentile ranks; larger values receive larger ranks."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values), dtype=float)
    if len(values) == 1:
        return np.ones(1)
    cursor = 0
    while cursor < len(values):
        end = cursor + 1
        while end < len(values) and values[order[end]] == values[order[cursor]]:
            end += 1
        result[order[cursor:end]] = (cursor + end - 1) / (2 * (len(values) - 1))
        cursor = end
    return result


def rank_anchor(source, config=None):
    cfg = validate_config(config)
    gt = source.confusion[0].sum(axis=-1)
    supported = gt[:, 2:4] > 0
    eligible = supported.any(axis=1)
    if not eligible.all() and cfg["missing_critical_policy"] == "error":
        raise ValueError("Some source events have no GT-supported critical class")
    if not eligible.any():
        raise ValueError("No source event supports a critical class")
    iou = _iou_percent(source.confusion)
    damage = (iou[:, eligible, 2:4] * supported[eligible]).sum(axis=-1) / supported[eligible].sum(axis=-1)
    event_ranks = np.column_stack([percentile_ranks(damage[:, j]) for j in range(damage.shape[1])])
    tail = np.quantile(event_ranks, cfg["critical_rank_quantile"], axis=1, method="linear")
    risk = source.clean.mean(axis=1) - cfg["anchor_event_risk_penalty"] * source.clean.std(axis=1, ddof=0)
    score = (percentile_ranks(source.augmented.mean(axis=1)) + percentile_ranks(risk) + percentile_ranks(tail)) / 3
    selected = int(source.updates[int(np.argmax(score))])
    detail = {"critical_tail_included_events": [e for e,ok in zip(source.events,eligible) if ok],
              "critical_tail_excluded_events": [e for e,ok in zip(source.events,eligible) if not ok],
              "all_other_statistics_use_events": len(source.events)}
    return selected, score, detail


def isotonic(values):
    """Increasing least-squares isotonic regression, equal observation weights."""
    blocks = []
    for value in np.asarray(values, dtype=float):
        blocks.append([float(value), 1])
        while len(blocks) >= 2 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            right, left = blocks.pop(), blocks.pop()
            blocks.append([left[0] + right[0], left[1] + right[1]])
    return np.asarray([total / weight for total, weight in blocks for _ in range(weight)])


def smooth(values, width=5):
    values = np.asarray(values, dtype=float)
    half = width // 2
    padded = np.pad(values, [(half,half)] + [(0,0)] * (values.ndim-1), mode="edge")
    return sum(padded[i:i+len(values)] for i in range(width)) / float(width)


def phase_breakpoints(values, minimum_length=3):
    """Independent linear fits to [0,e], [e+1,q], [q+1,N-1]."""
    y = isotonic(values)
    n = len(y)
    x = np.arange(n, dtype=float)
    prefix = [np.r_[0.,np.cumsum(v)] for v in (x,y,x*x,x*y,y*y)]
    costs = np.full((n,n), np.inf)
    for start in range(n-minimum_length+1):
        ends = np.arange(start+minimum_length-1, n)
        count = ends-start+1
        sx,sy,sxx,sxy,syy = [p[ends+1]-p[start] for p in prefix]
        costs[start,ends] = np.maximum(0., syy-sy*sy/count-(sxy-sx*sy/count)**2/(sxx-sx*sx/count))
    pairs = [(e,q) for e in range(minimum_length-1,n-2*minimum_length)
             for q in range(e+minimum_length,n-minimum_length)]
    return min(pairs, key=lambda eq:(costs[0,eq[0]]+costs[eq[0]+1,eq[1]]+costs[eq[1]+1,n-1], *eq))


def hard_gain(values, mature, anchor):
    x, gain = values[mature], values[anchor]-values[mature]
    slopes = [(gain[i]-gain[j])/(x[i]-x[j]) for i in range(len(x))
              for j in range(i+1,len(x)) if x[i] != x[j]]
    slope = float(np.median(slopes)) if slopes else 0.
    return float(np.median(gain)+slope*(x.min()-np.median(x)))


def select_checkpoint(source, config=None, anchor_update=None):
    """Return a source-only decision, including candidates, votes, margins and flags."""
    cfg = validate_config(config)
    clean,augmented,ciou,aiou,cm = source.clean,source.augmented,source.clean_iou,source.augmented_iou,source.confusion
    n,k = clean.shape
    computed_anchor,_,anchor_detail = rank_anchor(source,cfg)
    anchor = computed_anchor if anchor_update is None else int(anchor_update)
    matches = np.flatnonzero(source.updates == anchor)
    if not len(matches):
        raise ValueError("Anchor update is not on the source checkpoint grid")
    first,second = [],[]
    for j in range(k):
        e,q = phase_breakpoints(np.delete(clean,j,axis=1).mean(axis=1),cfg["minimum_segment_length"])
        first.append(e); second.append(q)
    early = min(first)
    midpoint = (early+min(second))/2
    transition = min(range(n),key=lambda t:(abs(t-midpoint),t))
    anchor_index = int(matches[0])
    fitted = isotonic(clean.mean(axis=1))
    lo,hi = sorted((transition,anchor_index))
    level = fitted[lo]+cfg["maturity_alpha"]*(fitted[hi]-fitted[lo])
    mature = min(range(lo,hi+1),key=lambda t:(abs(fitted[t]-level),t))
    idx = [early,transition,mature,anchor_index]
    if not early < transition < mature < anchor_index:
        raise ValueError(f"Invalid ETMA stages E<T<M<A: {dict(zip(ROLES,idx))}")
    votes = np.zeros(4,dtype=int)
    for held in range(k):
        keep = np.arange(k) != held
        macro = smooth(clean[:,keep].mean(axis=1),cfg["smooth_width"])
        features = []
        for c in idx:
            future = min(c+cfg["vote_lookahead"],n-1)
            features.append([ciou[c,keep,2].mean(),(augmented[c,keep]-clean[c,keep]).mean(),
                clean[c,keep].std(ddof=0),macro[c]-macro[max(0,c-cfg["vote_lookback"])],
                (macro[future]-macro[c])/max(1,future-c)])
        features = np.asarray(features)
        span = np.ptp(features,axis=0)
        z = np.divide(features-features.min(axis=0),span,out=np.full_like(features,.5),where=span>0)
        z[:,2:] = 1-z[:,2:]
        votes[int(np.argmax(z.sum(axis=1)))] += 1
    w = cfg["local_half_window"]
    local = np.asarray([ciou[max(0,c-w):min(n,c+w+1),:,2].mean(axis=0).mean() for c in idx])
    delta = augmented[anchor_index]-augmented[mature]
    tail_n = cfg["tail_events"]
    margins = {
        "vote": float((votes[3]-max(votes[:3])-cfg["vote_offset"])/k),
        "tail": float(np.sort(clean[anchor_index])[:tail_n].mean()-np.sort(clean[mature])[:tail_n].mean()),
        "dam": float(max(ciou[anchor_index,:,2].mean()-ciou[mature,:,2].mean()+cfg["damaged_tolerance_pp"],
                   delta.mean()-cfg["paired_gain_se_multiplier"]*delta.std(ddof=1)/np.sqrt(k))),
        "flat": float(local[3]-local[2]+local.std(ddof=0)),
        "hard": min(hard_gain(clean,mature,anchor_index),hard_gain(augmented,mature,anchor_index)),
    }
    risk = min(margins.values())
    initial = "M" if risk < -cfg["risk_numerical_epsilon"] else "A"
    counts = cm.sum(axis=-1)
    fpr = np.asarray([float(-np.divide(cm[c,:,0,2],counts[c,:,0],out=np.zeros(k),where=counts[c,:,0]>0).mean()) for c in idx])
    damaged = smooth(aiou[:,:,2],cfg["smooth_width"])
    slopes = []
    for c in idx:
        lo,hi = max(c-cfg["trend_half_window"],0),min(c+cfg["trend_half_window"],n-1)
        slopes.append(float(np.sort((damaged[hi]-damaged[lo])/(hi-lo))[:tail_n].mean()))
    slopes = np.asarray(slopes)
    flags = {"g_T": bool(fpr[2]>fpr[3]-fpr.std(ddof=0)),
             "g_slope": bool(slopes[1]<slopes[3]-slopes.std(ddof=0))}
    role = initial
    if role != "A" and flags["g_T"]:
        role = "T"
    if flags["g_slope"]:
        role = "M"
    return {"candidate_updates":dict(zip(ROLES,[int(source.updates[i]) for i in idx])),
        "candidate_indices":dict(zip(ROLES,idx)),"first_break_indices":first,"second_break_indices":second,
        "mature_target_level":float(level),"votes":dict(zip(ROLES,[int(v) for v in votes])),
        "risk_margins":margins,"unified_risk":risk,"initial_role":initial,"flags":flags,
        "negative_background_damaged_fpr":fpr.tolist(),"aug_damaged_tail_slopes":slopes.tolist(),
        "selected_role":role,"selected_update":int(source.updates[idx[ROLES.index(role)]]),
        "anchor_details":anchor_detail,"anchor_override":anchor_update is not None,
        "target_used_for_selection":False}
