from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from cartpole.dynamics import CartPoleState


class Controller(Protocol):
    def act(self, state: CartPoleState) -> int:
        """Return 0 to push left or 1 to push right."""


@dataclass(frozen=True)
class AngleController:
    """A deliberately simple baseline: push in the direction the pole is falling."""

    def act(self, state: CartPoleState) -> int:
        """Return an action using only the pole angle.

        This is not a good controller, but it is a useful first baseline.
        """
        # TODO: If theta is positive, choose one direction. If negative, choose
        # the other. Then observe whether your sign convention is correct.
        if state.theta > 0:
            return 1
        else:
            return 0


@dataclass(frozen=True)
class DampedAngleController:
    k: float

    def act(self, state: CartPoleState) -> int:
        score = state.theta + self.k * state.theta_dot

        if score > 0:
            return 1
        else:
            return 0


@dataclass(frozen=True)
class LinearController:
    weights: np.ndarray
    bias: float = 0.0

    @classmethod
    def random(cls, rng: np.random.Generator, scale: float = 1.0) -> LinearController:
        """Create a random linear controller.

        In the evolutionary trainer, each random controller is one candidate in
        the initial population.
        """
        # TODO: Sample 4 weights, one for each state variable.
        # TODO: Start with bias = 0.0 unless you want to experiment.
        weights = rng.normal(0, scale, size=4)
        return LinearController(weights, bias=0.0)

    def act(self, state: CartPoleState) -> int:
        """Map state to a left/right action.

        Compute:
          score = dot(weights, state_vector) + bias

        Then convert the continuous score into a discrete action.
        """
        # TODO: Use state.as_array() and np.dot().
        # TODO: Return 1 if score is positive, else 0.
        score = np.dot(self.weights, state.as_array()) + self.bias

        if score > 0:
            return 1
        else:
            return 0

    def mutated(
        self,
        rng: np.random.Generator,
        mutation_scale: float = 0.1,
    ) -> LinearController:
        """Return a slightly changed copy of this controller.

        This is the "variation" part of evolutionary search. Good controllers
        are copied, then small random changes explore nearby behavior.
        """
        # TODO: Add random Gaussian noise to weights and bias.
        # TODO: Return a new LinearController; do not mutate this one in place.
        new_weights = self.weights + rng.normal(0, mutation_scale, self.weights.size)

        new_bias = self.bias + rng.normal(0, mutation_scale)

        return LinearController(new_weights, new_bias)

@dataclass(frozen=True)
class StochasticLinearPolicy:
    weights: np.ndarray
    bias: float = 0.0

    def act(self, state: CartPoleState, rng: np.random.Generator) -> int:
        u = rng.random()
        p_right = self.prob_right(state)

        if u < p_right:
            return 1
        else:
            return 0

    def prob_right(self, state: CartPoleState) -> float:
        score = np.dot(self.weights, state.as_array()) + self.bias

        # Sigmoid function
        return 1 / (1 + np.exp(-score))

    def log_prob(self, state: CartPoleState, action: int) -> float:
        p = self.prob_right(state)
        
        if action == 1:
            return np.log(p)
        else:
            return np.log(1 - p)

    def grad_log_prob(self, state: CartPoleState, action: int) -> tuple[np.ndarray, float]:
        p = self.prob_right(state)

        grad_w = (action - p) * state.as_array()
        grad_b = (action - p)

        return grad_w, grad_b