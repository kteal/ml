from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy import sin, cos


@dataclass(frozen=True)
class CartPoleParams:
    gravity: float = 9.8
    cart_mass: float = 1.0
    pole_mass: float = 0.1
    half_pole_length: float = 0.5
    force_mag: float = 10.0
    dt: float = 0.02


DEFAULT_CARTPOLE_PARAMS = CartPoleParams()


@dataclass(frozen=True)
class CartPoleState:
    x: float
    x_dot: float
    theta: float
    theta_dot: float

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.x_dot, self.theta, self.theta_dot], dtype=float)


def initial_state(theta: float = 0.05) -> CartPoleState:
    """Return the starting state for one episode.

    You will use this when you want a repeatable, easy-to-debug initial
    condition. `theta` should be a small angle away from perfectly upright.
    """
    return CartPoleState(x=0.0, x_dot=0.0, theta=theta, theta_dot=0.0)


def random_initial_state(
    rng: np.random.Generator,
    x_range: float = 0.05,
    x_dot_range: float = 0.05,
    theta_range: float = 0.20,
    theta_dot_range: float = 0.05,
) -> CartPoleState:
    """Return a random near-upright state for more robust evaluation.

    Later, this helps answer a key control/ML question: did the controller
    learn one exact start state, or does it work across a range of starts?
    """
    # TODO: Sample x, x_dot, theta, and theta_dot uniformly from small ranges.
    # TODO: Return them as a CartPoleState.
    return CartPoleState(
        x=rng.random() * x_range * 2 - x_range,
        x_dot=rng.random() * x_dot_range * 2 - x_dot_range,
        theta=rng.random() * theta_range * 2 - theta_range,
        theta_dot=rng.random() * theta_dot_range * 2 - theta_dot_range,
    )


def step(
    state: CartPoleState,
    action: int,
    params: CartPoleParams = DEFAULT_CARTPOLE_PARAMS,
) -> CartPoleState:
    """Advance the CartPole dynamics by one time step.

    `action` is discrete:
      - `0` pushes left
      - `1` pushes right

    This function is the simulator, or "plant." It should:
      1. Convert the discrete action into a left/right force.
      2. Compute cart acceleration and pole angular acceleration.
      3. Integrate those accelerations over `params.dt`.
      4. Return the next CartPoleState.

    The pole angle convention used here is theta = 0 for upright. Theta is clockwise.
    """
    # TODO: Implement the standard CartPole dynamics equations.
    # TODO: Start with simple Euler integration:
    #   next_x = x + dt * x_dot
    #   next_x_dot = x_dot + dt * x_acc
    #   next_theta = theta + dt * theta_dot
    #   next_theta_dot = theta_dot + dt * theta_acc

    # Convert action into force
    if action == 0:
        force = -params.force_mag
    elif action == 1:
        force = params.force_mag
    else:
        raise ValueError(f"Action must have discrete value 0 or 1, has value {action}")

    m_c = params.cart_mass
    m_p = params.pole_mass
    l = params.half_pole_length
    g = params.gravity
    dt = params.dt
    x = state.x
    x_dot = state.x_dot
    theta = state.theta
    theta_dot = state.theta_dot

    # Compute accelerations
    x_ddot = (force - m_p * g * sin(theta) * cos(theta) + m_p * l * (theta_dot**2) * sin(theta)) / (
        m_c + m_p * sin(theta) ** 2
    )
    theta_ddot = (g * sin(theta) - cos(theta) * x_ddot) / l

    # Integrate
    next_x = x + dt * x_dot
    next_x_dot = x_dot + dt * x_ddot
    next_theta = theta + dt * theta_dot
    next_theta_dot = theta_dot + dt * theta_ddot

    return CartPoleState(x=next_x, x_dot=next_x_dot, theta=next_theta, theta_dot=next_theta_dot)


def is_terminal(
    state: CartPoleState,
    x_limit: float = 2.4,
    theta_limit_radians: float = 12.0 * np.pi / 180.0,
) -> bool:
    """Return True if an episode should stop.

    CartPole usually terminates when either the cart leaves the track or the
    pole angle is too far from upright.
    """
    # TODO: Check whether abs(x) or abs(theta) has exceeded its limit.
    return abs(state.x) > x_limit or abs(state.theta) > theta_limit_radians
