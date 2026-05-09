from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import time

from cartpole.controllers import LinearController
from cartpole.eval import score_controller
from cartpole.dynamics import random_initial_state


@dataclass(frozen=True)
class EvoConfig:
    population_size: int = 64
    elite_count: int = 8
    generations: int = 40
    mutation_scale: float = 0.25
    episodes_per_controller: int = 3
    max_steps: int = 500
    seed: int = 0


DEFAULT_EVO_CONFIG = EvoConfig()


@dataclass(frozen=True)
class GenerationStats:
    generation: int
    best_score: float
    mean_score: float
    best_controller: LinearController


def make_initial_population(
    rng: np.random.Generator,
    size: int,
) -> list[LinearController]:
    """Create the first generation of candidate controllers."""
    # TODO: Return `size` random LinearController instances.
    return [LinearController.random(rng) for _ in range(size)]


def next_generation(
    rng: np.random.Generator,
    ranked: list[tuple[float, LinearController]],
    config: EvoConfig,
) -> list[LinearController]:
    """Create the next population from the current ranked population.

    `ranked` should be sorted best-first as `(score, controller)` tuples.
    The usual evolutionary recipe is:
      1. Keep the top few controllers unchanged. These are the elites.
      2. Fill the rest of the population with mutated copies of elites.
    """
    # TODO: Extract the top `elite_count` controllers.
    # TODO: Copy elites into the new population.
    # TODO: Repeatedly choose an elite parent and append parent.mutated(...).
    elites = [controller for (_, controller) in ranked[0 : config.elite_count]]
    new_gen = list(elites)

    while len(new_gen) < config.population_size:
        source = elites[rng.integers(0, len(elites))]
        new_gen.append(source.mutated(rng, config.mutation_scale))

    return new_gen


def train(config: EvoConfig = DEFAULT_EVO_CONFIG) -> list[GenerationStats]:
    """Run evolutionary training.

    This is the high-level ML loop:
      1. Create a population of policies.
      2. Evaluate every policy.
      3. Rank policies by fitness.
      4. Record stats so you can plot learning progress.
      5. Build the next generation.
      6. Repeat.
    """
    # TODO: Create rng and initial population.
    # TODO: For each generation, score every controller.
    # TODO: Sort controllers by score, best first.
    # TODO: Save GenerationStats.
    # TODO: Print enough information to understand training progress.
    # TODO: Replace population with next_generation(...).
    rng = np.random.default_rng(config.seed)
    population = make_initial_population(rng, config.population_size)
    gen_stats = []

    for gen_idx in range(config.generations):
        start = time.perf_counter()
        initial_states = [random_initial_state(rng) for _ in range(config.episodes_per_controller)]
        scored_controllers: list[tuple[float, LinearController]] = []
        score_accumulator = 0

        for controller in population:
            score = score_controller(
                controller,
                config.episodes_per_controller,
                config.max_steps,
                initial_states,
                config.seed,
            )
            score_accumulator += score
            scored_controllers.append((score, controller))

        scored_controllers = sorted(scored_controllers, key=lambda x: x[0], reverse=True)
        best_score, best_controller = scored_controllers[0]

        validation_score = score_controller(
            best_controller,
            episodes=5,
            max_steps=5000,
            initial_states=initial_states,
            seed=config.seed,
        )
        generation_stats = GenerationStats(
            gen_idx,
            best_score,
            score_accumulator / len(scored_controllers),
            best_controller,
        )
        gen_stats.append(generation_stats)
        population = next_generation(rng, scored_controllers, config)
        elapsed = time.perf_counter() - start
        print(
            f"Gen {gen_idx}: time={elapsed:.3f}s, best={generation_stats.best_score}, mean={generation_stats.mean_score}, validation_best={validation_score}"
        )

    return gen_stats


if __name__ == "__main__":
    config = EvoConfig(
        population_size=64,
        elite_count=8,
        generations=40,
        mutation_scale=0.25,
        episodes_per_controller=5,
        max_steps=500,
        seed=0,
    )
    stats = train(config)
    last_generation = stats[-1]

    print(
        f"Generation {len(stats)}: Best controller weights: {last_generation.best_controller.weights}, Best controller bias: {last_generation.best_controller.bias}"
    )
