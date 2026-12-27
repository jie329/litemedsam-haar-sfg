"""P2 protocol. Define all groups from the locked B2 validation rows, before pairing."""
import math
from statistics import fmean, median

LOCKED_SPLITS = {
    "train.csv": "47f0a7f3d4fb48149122bbfab8e1b374dfd5f51465e0645245ab27255f547a8d",
    "val.csv": "cb3d8d7e4dfafd7ea91688da788d017e14578b0b0dd6150bf92b913ce871517b",
}
B2_RUN = "baseline2_lora_20261219_003718_602232"
B2_FEATURES_SHA256 = "09ffcb541d67b7cf824455535c3f61c7bbf6042adce3e5b348ffa5b9ec511013"
GROUP_LABELS = {
    "all": "全验证集", "area_lt_007": "小病灶", "contrast_lt_55": "超低对比度",
    "b2_worst20": "B2 Worst-20",
}


def validation_groups(b2):
    order = sorted(b2, key=lambda name: (b2[name]["dice"], name))
    return {
        "all": order,
        "area_lt_007": [n for n in order if b2[n]["area"] < 0.07],
        "contrast_lt_55": [n for n in order if b2[n]["contrast"] < 5.5],
        "b2_worst20": order[:20],
    }


def _index(rows, names):
    index = {}
    for row in rows:
        name = row["image"]
        if name in index or name not in names:
            raise ValueError(f"Repeated or non-validation row: {name}")
        item = {k: float(row[k]) for k in ("dice", "hd95", "nsd", "area", "contrast")}
        if not all(math.isfinite(v) and v >= 0 for v in item.values()):
            raise ValueError(f"Invalid measurement for {name}")
        index[name] = item
    if index.keys() != names:
        raise ValueError("Missing validation image(s)")
    return index


def paired_summary(rows2, rows3, names):
    """Use exact file identifiers, not each model's independently sorted rank."""
    b2 = _index(rows2, names)
    groups = validation_groups(b2)
    b3 = _index(rows3, names)
    for name in names:
        for key in ("area", "contrast"):
            if not math.isclose(b2[name][key], b3[name][key], rel_tol=0, abs_tol=1e-10):
                raise ValueError(f"Image feature mismatch: {name}, {key}")
    summary = {}
    for key, ids in groups.items():
        if not ids:
            raise ValueError(f"Empty subgroup: {key}")
        row = {"n": len(ids)}
        for metric in ("dice", "hd95", "nsd"):
            one = fmean(b2[n][metric] for n in ids)
            two = fmean(b3[n][metric] for n in ids)
            row[metric] = (one, two, two - one)
        diffs = [b3[n]["dice"] - b2[n]["dice"] for n in ids]
        row.update(improved=sum(x > 0 for x in diffs), median_delta_dice=median(diffs))
        summary[key] = row
    return summary
