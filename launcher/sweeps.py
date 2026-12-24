"""Sweeps of config1: a parameter written as <name>_list takes each of its values."""

SWEEP_SUFFIX = "_list"


def toggle_sweep(block, key):
    """Turn a constant of the model into a sweep of one point, or back."""
    if key.endswith(SWEEP_SUFFIX):
        new_key, change = key.removesuffix(SWEEP_SUFFIX), lambda values: values[0]
    else:
        new_key, change = key + SWEEP_SUFFIX, lambda value: [value]
    entries = {
        (new_key if k == key else k): (change(v) if k == key else v)
        for k, v in block.items()
    }
    block.clear()
    block.update(entries)


def n_sweep_points(cm):
    """Points of the sweep of the selected model, for each size."""
    block = cm["CM"][cm["CM"]["selection"]]
    lengths = [
        len(values)
        for key, values in block.items()
        if key.endswith(SWEEP_SUFFIX) and isinstance(values, list)
    ]
    if cm["mode"] == "zip":
        return min(lengths, default=0)
    points = 1
    for length in lengths:
        points *= length
    return points
