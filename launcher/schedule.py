"""
Edition of config0 "schedule": the periods of every stage (docs/05).

learning_rate holds three parallel lists indexed [eon][era][period], one eon
per stage. Eras have no effect: they are kept as loaded, and a new period goes
to the last era of its stage.
"""

import copy

PERIOD_KEYS = ("epochs_struct", "modes_struct", "lr_struct")


def n_stages(schedule):
    return len(schedule["learning_rate"]["epochs_struct"])


def periods(schedule, stage):
    """(era, period) of every period of the stage, in order."""
    eras = schedule["learning_rate"]["epochs_struct"][stage]
    return [(e, p) for e, era in enumerate(eras) for p in range(len(era))]


def get_period(schedule, stage, era, period):
    """(epochs, trained codes, learning rates) of a period."""
    rates = schedule["learning_rate"]
    return tuple(rates[key][stage][era][period] for key in PERIOD_KEYS)


def set_period(schedule, stage, era, period, key, value):
    schedule["learning_rate"][key][stage][era][period] = value


def add_period(schedule, stage):
    """Repeat the last period of the stage."""
    for key in PERIOD_KEYS:
        era = schedule["learning_rate"][key][stage][-1]
        era.append(copy.deepcopy(era[-1]))


def remove_period(schedule, stage, era, period):
    """Remove a period; the only one of a stage stays."""
    if len(periods(schedule, stage)) == 1:
        return
    for key in PERIOD_KEYS:
        eras = schedule["learning_rate"][key][stage]
        del eras[era][period]
        if not eras[era]:
            del eras[era]


def set_n_stages(schedule, n):
    """
    One eon per stage: the missing ones repeat the last, the extra ones go. A
    diag_shift with one curve per stage follows.
    """
    curves = schedule["diag_shift"]
    has_curve_per_stage = isinstance(curves, list) and len(curves) == n_stages(schedule)
    lists = [schedule["learning_rate"][key] for key in PERIOD_KEYS]
    if has_curve_per_stage:
        lists.append(curves)
    for stages in lists:
        del stages[n:]
        while len(stages) < n:
            stages.append(copy.deepcopy(stages[-1]))


def total_epochs(schedule):
    return sum(
        epochs
        for eras in schedule["learning_rate"]["epochs_struct"]
        for era in eras
        for epochs in era
        if isinstance(epochs, int)
    )
