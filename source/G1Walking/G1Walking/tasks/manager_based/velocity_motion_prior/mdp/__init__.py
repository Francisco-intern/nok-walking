"""MDP terms for the G1 command-conditioned velocity task.

Re-exports the upstream locomotion-velocity mdp (which itself re-exports
``isaaclab.envs.mdp``) so env configs can use one namespace, plus the
project-local terms defined in this package.
"""

from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *  # noqa: F401, F403

from .commands import *  # noqa: F401, F403
from .curriculum import *  # noqa: F401, F403
from .events import *  # noqa: F401, F403
from .rewards import *  # noqa: F401, F403
from .terminations import *  # noqa: F401, F403
