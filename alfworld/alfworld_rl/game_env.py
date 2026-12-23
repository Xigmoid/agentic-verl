"""Single ALFWorld game environment (one TextWorld PDDL game per instance).

We deliberately do **not** use ``AlfredTWEnv.init_env`` / ``textworld.gym``:

* ``textworld.gym``'s batch env resets *all* slots at once (close + reload),
  so a trajectory cannot be bound to a specific game;
* ``AlfredTWEnv.init_env`` hardcodes ``auto_reset=False`` and hides
  ``batch_size``/``auto_reset`` behind a config dict.

Instead we start one TextWorld env per game file
(``textworld.start`` + the ALFWorld demangler/infos wrappers).  ``load()`` is
the expensive part (~0.3s, it also dlopen()s a 34MB fast-downward library);
``reset()`` re-creates the PDDL state (~0.15s) and every ``step()`` is ~25ms.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Optional

import textworld

from . import patches

# ALFWorld's own wrappers: demangle entity names ("apple 1" -> "apple") and
# expose the game file in the info dict.
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

REQUEST_INFOS = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])


@dataclass
class StepResult:
    obs: str
    won: bool
    done: bool
    admissible_commands: list[str] = field(default_factory=list)
    score: Optional[float] = None


class GameEnv:
    """A single loaded ALFWorld game that can be replayed many times."""

    def __init__(self, game_file: str):
        patches.apply()
        self.game_file = game_file
        self._lock = threading.Lock()
        self.env = textworld.start(
            game_file,
            REQUEST_INFOS,
            wrappers=[AlfredDemangler(shuffle=False), AlfredInfos()],
        )

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _info(state) -> dict[str, Any]:
        return {
            "won": bool(state["won"]),
            "admissible_commands": list(state["admissible_commands"]),
        }

    # -- api -------------------------------------------------------------
    def reset(self) -> StepResult:
        with self._lock:
            state = self.env.reset()
            info = self._info(state)
            return StepResult(
                obs=state.feedback,
                won=info["won"],
                done=info["won"],
                admissible_commands=info["admissible_commands"],
            )

    def step(self, action: str) -> StepResult:
        with self._lock:
            state, _reward, done = self.env.step(action)
            info = self._info(state)
            return StepResult(
                obs=state.feedback,
                won=info["won"],
                done=bool(done) or info["won"],
                admissible_commands=info["admissible_commands"],
                score=getattr(state, "score", None),
            )

    def close(self) -> None:
        with self._lock:
            try:
                self.env.close()
            except Exception:
                pass
