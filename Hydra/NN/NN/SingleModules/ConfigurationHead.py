"""Heads that read the spin configuration besides the backbone output."""

import flax.linen as nn
import jax.typing as jt


class ConfigurationHead(nn.Module):
    """
    Base class of the heads that need the spin configuration s (B, L0, L1, 1)
    besides the backbone output: head(features, configuration). Sequential
    and Sequivariant hand it to their last module through apply_head; any
    other flux module calls head(features) and the head refuses it.
    """


def apply_head(
    head: nn.Module, features: jt.ArrayLike, configuration: jt.ArrayLike
) -> jt.ArrayLike:
    """head(features, configuration) for a ConfigurationHead, head(features) otherwise."""
    if isinstance(head, ConfigurationHead):
        return head(features, configuration)
    return head(features)
