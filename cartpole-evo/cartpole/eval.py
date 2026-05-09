from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from cartpole.controllers import (
    Controller,
)
from cartpole.dynamics import (
    DEFAULT_CARTPOLE_PARAMS,
    CartPoleParams,
    CartPoleState,
    initial_state,
    random_initial_state,
    step,
    is_terminal,
)
import numpy as np


@dataclass(frozen=True)
class EpisodeResult:
    steps: int
    total_reward: float
    final_state: CartPoleState


@dataclass()
class EpisodeLog:
    controller: Controller
    states: list[CartPoleState]
    actions: list[int]
    params: CartPoleParams
    result: EpisodeResult


def run_episode(
    controller: Controller,
    initial: CartPoleState | None = None,
    params: CartPoleParams = DEFAULT_CARTPOLE_PARAMS,
    max_steps: int = 500,
) -> EpisodeResult:
    """Run one controller until failure or max_steps.

    This is often called a rollout or episode. The basic loop is:
      1. Observe current state.
      2. Ask the controller for an action.
      3. Advance the simulator one step.
      4. Add reward.
      5. Stop if terminal.
    """
    # TODO: Initialize state.
    # TODO: Loop up to max_steps.
    # TODO: Use is_terminal(), controller.act(), and step().
    # TODO: Return EpisodeResult with steps, total reward, and final state.
    if initial is None:
        state = initial_state()
    else:
        state = initial
    step_count = 0

    while step_count < max_steps:
        action = controller.act(state)
        state = step(state, action, params)
        step_count += 1

        if is_terminal(state):
            break

    return EpisodeResult(steps=step_count, total_reward=step_count, final_state=state)


def collect_episode_log(
    controller: Controller,
    initial: CartPoleState | None = None,
    params: CartPoleParams = DEFAULT_CARTPOLE_PARAMS,
    max_steps: int = 500,
) -> EpisodeLog:
    """Run one controller until failure or max_steps. Record everything in the EpisodeLog

    This is often called a rollout or episode. The basic loop is:
      1. Observe current state.
      2. Ask the controller for an action.
      3. Advance the simulator one step.
      4. Add reward.
      5. Stop if terminal.
    """
    states: list[CartPoleState] = []
    actions: list[int] = []

    if initial is None:
        state = initial_state()
    else:
        state = initial
    step_count = 0
    states.append(state)

    while step_count < max_steps:
        action = controller.act(state)
        state = step(state, action, params)
        step_count += 1

        states.append(state)
        actions.append(action)

        if is_terminal(state):
            break

    result = EpisodeResult(steps=step_count, total_reward=step_count, final_state=state)

    return EpisodeLog(controller, states, actions, params, result)


def score_controller(
    controller: Controller,
    episodes: int = 5,
    max_steps: int = 500,
    initial_states: Sequence[CartPoleState] | None = None,
    seed: int = 0,
) -> float:
    """Return the average reward over several episodes.

    A single episode can be misleading. Averaging over several starts gives a
    better estimate of how good the controller is.
    """
    # TODO: If initial_states is None, generate random starting states.
    # TODO: Run one episode for each start state.
    # TODO: Return mean total_reward.
    rng = np.random.default_rng(seed)

    if initial_states is None:
        initial_states = [random_initial_state(rng) for _ in range(episodes)]

    scores = []
    for initial_state in initial_states:
        result = run_episode(controller, initial_state, max_steps=max_steps)
        scores.append(result.total_reward)

    return np.mean(scores)
