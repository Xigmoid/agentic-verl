"""visual2code (看图写代码) ReAct agent loop for verl — package init.

Follows the same contract as ``alfworld_rl`` / ``search_r1_rl``:

* ``prompt_ids``    : system prompt + user task (reference image + instruction)
* ``response_ids``  : assistant tokens (trainable, mask 1) + observation tokens
                      (not trainable, mask 0)
* ``reward_score``  : format reward + CLIP similarity between the rendered
                      image and the reference image

Registering this package (importing :mod:`v2code_rl.agent_loop`) makes the
``v2code_agent`` loop available to verl's agent-loop registry.
"""

from .agent_loop import Visual2CodeAgentLoop  # noqa: F401

__all__ = ["Visual2CodeAgentLoop"]
