"""Exact opening-hand probabilities and reproducible deck simulations."""

from __future__ import annotations

from math import comb
import random


def validate_counts(total: int, basic_pokemon: int, basic_energy: int, hand_size: int = 7) -> None:
    """Check that three mutually exclusive card categories define a valid deck."""
    values = (total, basic_pokemon, basic_energy, hand_size)
    if any(type(value) is not int for value in values):
        raise TypeError("All card counts and hand_size must be integers")
    if total <= 0 or not 0 <= hand_size <= total:
        raise ValueError("Require total > 0 and 0 <= hand_size <= total")
    if basic_pokemon < 0 or basic_energy < 0 or basic_pokemon + basic_energy > total:
        raise ValueError("Basic Pokemon and Basic Energy must be disjoint, nonnegative counts")


def opening_probabilities(total: int, basic_pokemon: int, basic_energy: int,
                          hand_size: int = 7) -> dict[str, float]:
    """Exact probabilities for a uniformly shuffled deck, drawn without replacement.

    P(no Pokemon) = C(N-P,h)/C(N,h).
    P(Pokemon and Energy) = 1 - P(no Pokemon) - P(no Energy)
                            + P(neither).
    """
    validate_counts(total, basic_pokemon, basic_energy, hand_size)

    total_hands = comb(total, hand_size)

    def miss_count(count: int) -> int:
        return comb(total - count, hand_size)

    no_pokemon = miss_count(basic_pokemon)
    # Inclusion-exclusion on integer hand counts avoids rounding cancellation.
    both = (total_hands - no_pokemon - miss_count(basic_energy)
            + miss_count(basic_pokemon + basic_energy))
    return {"mulligan": no_pokemon / total_hands,
            "pokemon_and_energy": both / total_hands}


def simulate_openings(total: int, basic_pokemon: int, basic_energy: int,
                      hand_size: int = 7, trials: int = 20_000, seed: int = 20261220) -> dict[str, float]:
    """Estimate both opening probabilities using seeded, independent samples without replacement."""
    validate_counts(total, basic_pokemon, basic_energy, hand_size)
    if type(trials) is not int or trials <= 0:
        raise ValueError("trials must be a positive integer")
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    cards = [0] * basic_pokemon + [1] * basic_energy + [2] * (total - basic_pokemon - basic_energy)
    rng = random.Random(seed)
    no_pokemon = both = 0
    for _ in range(trials):
        hand = rng.sample(cards, hand_size)
        has_pokemon = 0 in hand
        no_pokemon += not has_pokemon
        both += has_pokemon and 1 in hand
    return {"mulligan": no_pokemon / trials, "pokemon_and_energy": both / trials}
