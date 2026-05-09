# CartPole Evolution Project

This is a small learning project for exploring control, simulation, and
reinforcement-learning ideas from first principles.

The first goal is to evolve simple linear controllers for CartPole:

```text
action = sign(w0*x + w1*x_dot + w2*theta + w3*theta_dot + b)
```

## Layout

```text
cartpole/
  dynamics.py      # CartPole state and physics step
  controllers.py   # hand-coded and parameterized controllers
  eval.py          # episode rollout and scoring
  train_evo.py     # evolutionary training loop
  plot.py          # plotting helpers
```

## Run

Enter the Nix development shell:

```bash
nix develop
```

The shell provides Python with the project dependencies from `pyproject.toml`
available.

Without Nix, create a virtual environment if you want one, then install
dependencies:

```bash
python -m pip install -e .
```

The code is intentionally a scaffold. Most functions contain TODO comments
instead of finished implementations so you can write the important parts
yourself.

Run a smoke test import:

```bash
python -m cartpole.eval
```

Run the evolutionary trainer scaffold:

```bash
python -m cartpole.train_evo
```

## Notes

Angles are in radians. The upright pole position is `theta = 0`.
