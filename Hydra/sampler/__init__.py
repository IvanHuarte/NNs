from netket.sampler.rules import LocalRule

from Hydra.sampler.custom_rules import (
    Exchange,
    ExchangeJ1J2,
    InvertMagnetization,
    LocalRule_Z2,
)

__all__ = [
    "LocalRule",
    "LocalRule_Z2",
    "InvertMagnetization",
    "ExchangeJ1J2",
    "Exchange",
]

RULES = {
    "LocalRule": LocalRule,
    "LocalRule_Z2": LocalRule_Z2,
    "InvertMagnetization": InvertMagnetization,
    "ExchangeJ1J2": ExchangeJ1J2,
    "Exchange": Exchange,
}
