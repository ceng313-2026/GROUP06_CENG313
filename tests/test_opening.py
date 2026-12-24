"""Unit tests for exact and simulated opening-hand probabilities."""

import unittest
from math import comb
from itertools import combinations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.opening import opening_probabilities, simulate_openings


class OpeningHandTests(unittest.TestCase):
    def test_all_cards_are_basic_pokemon(self):
        result = opening_probabilities(60, 60, 0)
        self.assertEqual(result["mulligan"], 0.0)
        self.assertEqual(result["pokemon_and_energy"], 0.0)
        self.assertEqual(simulate_openings(60, 60, 0, trials=100), result)

    def test_no_basic_pokemon(self):
        result = opening_probabilities(60, 0, 20)
        self.assertEqual(result["mulligan"], 1.0)
        self.assertEqual(result["pokemon_and_energy"], 0.0)
        self.assertEqual(simulate_openings(60, 0, 20, trials=100), result)

    def test_no_basic_energy(self):
        result = opening_probabilities(60, 8, 0)
        self.assertEqual(result["pokemon_and_energy"], 0.0)
        self.assertEqual(simulate_openings(60, 8, 0, trials=100)["pokemon_and_energy"], 0.0)

    def test_small_hand_calculated_by_enumeration(self):
        # Deck P, E, O, O; two-card hands: 6 equally likely pairs.
        # No P: {E,O1}, {E,O2}, {O1,O2} = 3/6.
        # Both P and E: {P,E} = 1/6.
        result = opening_probabilities(4, 1, 1, hand_size=2)
        self.assertAlmostEqual(result["mulligan"], 3 / comb(4, 2))
        self.assertAlmostEqual(result["pokemon_and_energy"], 1 / comb(4, 2))

    def test_impossible_events_are_exactly_zero(self):
        self.assertEqual(opening_probabilities(3, 1, 0, 2)["pokemon_and_energy"], 0.0)
        self.assertEqual(opening_probabilities(60, 8, 29, 1)["pokemon_and_energy"], 0.0)
        self.assertEqual(opening_probabilities(60, 8, 29, 0),
                         {"mulligan": 1.0, "pokemon_and_energy": 0.0})

    def test_exhaustive_small_decks(self):
        # Independently enumerate each physical combination, not the formula.
        for total in range(1, 7):
            for pokemon in range(total + 1):
                for energy in range(total - pokemon + 1):
                    cards = [0] * pokemon + [1] * energy + [2] * (total - pokemon - energy)
                    for size in range(total + 1):
                        hands = list(combinations(cards, size))
                        expected = {
                            "mulligan": sum(0 not in h for h in hands) / len(hands),
                            "pokemon_and_energy": sum(0 in h and 1 in h for h in hands) / len(hands),
                        }
                        self.assertEqual(opening_probabilities(total, pokemon, energy, size), expected)

    def test_reproducible_simulation(self):
        self.assertEqual(simulate_openings(60, 8, 29, seed=41),
                         simulate_openings(60, 8, 29, seed=41))

    def test_analytic_and_simulation_agree(self):
        for index, (pokemon, energy) in enumerate(((6, 35), (8, 29))):
            exact = opening_probabilities(60, pokemon, energy)
            simulated = simulate_openings(60, pokemon, energy, trials=30_000, seed=20261220 + index)
            for event in exact:
                self.assertLess(abs(exact[event] - simulated[event]), 0.02)

    def test_invalid_counts(self):
        with self.assertRaises(ValueError):
            opening_probabilities(60, 50, 20)
        with self.assertRaises(ValueError):
            opening_probabilities(60, -1, 5)
        with self.assertRaises(ValueError):
            simulate_openings(60, 6, 35, trials=0)


if __name__ == "__main__":
    unittest.main()
