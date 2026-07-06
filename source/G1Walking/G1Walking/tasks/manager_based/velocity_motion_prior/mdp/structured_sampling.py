"""Pure category-sampling logic for structured velocity commands.

Kept free of Isaac Lab imports (torch only) so the sampling behavior is unit-testable
without the simulator (``tests/test_command_generator.py``). Used by
``commands.StructuredVelocityCommand``.
"""

from __future__ import annotations

import torch

# category indices (order matches StructuredVelocityCommandCfg.category_probs)
CAT_STANDING = 0
CAT_FORWARD_BACKWARD = 1
CAT_YAW_ONLY = 2
CAT_LATERAL_ONLY = 3
CAT_MIXED = 4

_RANGE_EPS = 0.05  # a range narrower than this cannot express a motion command


def validate_category_probs(probs) -> torch.Tensor:
    p = torch.as_tensor(probs, dtype=torch.float)
    if p.numel() != 5 or (p < 0).any():
        raise ValueError(f"category_probs must be 5 non-negative values, got {probs}")
    return p / p.sum()


def effective_category_cdf(
    probs: torch.Tensor,
    ranges_x: tuple[float, float],
    ranges_y: tuple[float, float],
    ranges_z: tuple[float, float],
    device,
) -> torch.Tensor:
    """CDF over categories, accounting for degenerate (zero-width) ranges.

    In early curriculum stages some ranges are (0, 0); a category whose active
    components are all degenerate would silently produce a standing command. That
    inflated the standing share to ~55% in stage A (yaw-only + lateral-only both
    collapsed) and starved walking data. Here the unavailable categories' probability
    mass is redistributed proportionally over the available *motion* categories; the
    standing share stays at its nominal value.
    """
    avail_x = max(abs(ranges_x[0]), abs(ranges_x[1])) > _RANGE_EPS
    avail_y = max(abs(ranges_y[0]), abs(ranges_y[1])) > _RANGE_EPS
    avail_z = max(abs(ranges_z[0]), abs(ranges_z[1])) > _RANGE_EPS
    available = torch.tensor(
        [True, avail_x, avail_z, avail_y, avail_x or avail_y or avail_z],
        device=device,
    )
    p = probs.to(device).clone()
    motion = p[1:] * available[1:].float()
    if motion.sum() > 0:
        # standing keeps its nominal share; motion mass renormalized over available
        motion = motion / motion.sum() * (1.0 - p[0])
        p = torch.cat([p[:1], motion])
    else:
        p = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device=device)
    return torch.cumsum(p / p.sum(), dim=0)


def sample_structured_commands(
    n: int,
    ranges_x: tuple[float, float],
    ranges_y: tuple[float, float],
    ranges_z: tuple[float, float],
    category_probs: torch.Tensor,
    device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample n commands: draw a category (range-aware), sample surviving components.

    Returns (commands [n, 3], categories [n]).
    """
    cdf = effective_category_cdf(category_probs, ranges_x, ranges_y, ranges_z, device)
    r = torch.empty(n, device=device)
    cmd = torch.stack(
        [r.uniform_(*ranges_x).clone(), r.uniform_(*ranges_y).clone(), r.uniform_(*ranges_z).clone()],
        dim=1,
    )
    cat = torch.searchsorted(cdf, r.uniform_(0.0, 1.0)).clamp(max=4)
    zero_vx = (cat == CAT_STANDING) | (cat == CAT_YAW_ONLY) | (cat == CAT_LATERAL_ONLY)
    zero_vy = (cat == CAT_STANDING) | (cat == CAT_FORWARD_BACKWARD) | (cat == CAT_YAW_ONLY)
    zero_yaw = (cat == CAT_STANDING) | (cat == CAT_FORWARD_BACKWARD) | (cat == CAT_LATERAL_ONLY)
    cmd[zero_vx, 0] = 0.0
    cmd[zero_vy, 1] = 0.0
    cmd[zero_yaw, 2] = 0.0
    return cmd, cat
