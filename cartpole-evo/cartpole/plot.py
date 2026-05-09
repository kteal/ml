from __future__ import annotations
import matplotlib.pyplot as plt

from collections.abc import Sequence

from cartpole.train_evo import GenerationStats
from cartpole.eval import EpisodeLog


def plot_training_history(history: Sequence[GenerationStats]) -> None:
    """Plot best and mean score over generations.

    This is a diagnostic tool. In ML, the plot is often more useful than the
    final number because it shows whether learning is stable, stalled, or noisy.
    """
    # TODO: Extract generation numbers, best scores, and mean scores.
    # TODO: Plot best and mean curves with labels.
    # TODO: Label the axes and show the plot.
    raise NotImplementedError


def plot_episode(log: EpisodeLog) -> None:
    """Plot an episode run."""
    steps = list(range(len(log.states)))
    x = [state.x for state in log.states]
    x_dot = [state.x_dot for state in log.states]
    theta = [state.theta for state in log.states]
    theta_dot = [state.theta_dot for state in log.states]

    plt.figure()

    plt.plot(steps, theta, label="theta (rad)")
    plt.plot(steps, x, label="x (m)")
    # plt.plot(steps, theta_dot, label="theta_dot (rad/s)", linestyle="--")

    plt.xlabel("Step")
    plt.ylabel("Value")
    plt.title("CartPole Episode")
    plt.legend()

    plt.grid(True)
    plt.show()
