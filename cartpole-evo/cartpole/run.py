from cartpole.controllers import (
    AngleController,
    DampedAngleController,
)
from cartpole.eval import collect_episode_log
from cartpole.plot import plot_episode

if __name__ == "__main__":
    controller = DampedAngleController(k=0.2)
    log = collect_episode_log(controller, max_steps=1000)
    plot_episode(log)
