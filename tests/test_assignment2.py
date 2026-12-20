"""Run from the project root with python -m unittest discover -s tests."""
import json
import tarfile
import unittest
from collections import Counter
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src import data, models, utils


class ExperimentTests(unittest.TestCase):
    def test_scale_export_preserves_log_odds_differences(self):
        rng = np.random.default_rng(19)
        x = rng.normal(size=(100, len(models.VALUE_FEATURES)))
        rows = pd.DataFrame(x, columns=models.VALUE_FEATURES)
        rows["game_id"] = np.repeat(range(50), 2)
        rows["won"] = (x[:, 0] + x[:, 2] > 0).astype(int)
        model, _, (tr, va) = models.train_value_model(rows)
        self.assertTrue(set(rows.iloc[tr].game_id).isdisjoint(rows.iloc[va].game_id))
        slopes = models.value_weights(model)
        expected = np.diff(model.decision_function(x))
        actual = np.diff(x, axis=0) @ np.array([slopes[k] for k in models.VALUE_FEATURES])
        np.testing.assert_allclose(expected, actual, atol=1e-10)

    def test_attack_unlocked_and_reply_prevented(self):
        db = {"cards": {"1": {"attacks": [7]}, "2": {"attacks": [8]}},
              "attacks": {"7": {"cost": [3], "damage": 100},
                          "8": {"cost": [], "damage": 100}}}
        weights = dict.fromkeys(models.VALUE_FEATURES, 0.0)
        weights["diff_hp_in_play"] = 0.01
        agent = models.SearchPolicy(db, [1], weights=weights)
        active = {"id": 1, "hp": 80, "energies": []}
        enemy = {"id": 2, "hp": 90, "energies": []}
        self.assertAlmostEqual(agent.projection(active, enemy, 3, True), 0.9)
        self.assertAlmostEqual(agent.projection(active, enemy, 3, False), -0.8)
        self.assertEqual(active["energies"], [])

    def test_deck_and_packaged_search(self):
        deck, db, cards, _ = data.load_assignment2_inputs()
        original = deck.copy()
        changed = data.setup_deck(deck, cards)
        self.assertEqual(deck, original)
        self.assertEqual(len(changed), 60)
        counts = Counter(db["cards"][str(i)]["name"] for i in changed)
        for name in ("Kyogre", "Ultra Ball"):
            self.assertEqual(counts[name], 4)
        weights = dict.fromkeys(models.VALUE_FEATURES, 0.0)
        with TemporaryDirectory() as tmp:
            archive = utils.build_submission(db, changed, tmp, policy_name="SearchPolicy",
                                             policy_options={"weights": weights})
            with tarfile.open(archive) as tar:
                self.assertEqual(set(tar.getnames()), {"main.py", "ptcg_policy.py", "deck.csv", "card_db.json"})
                self.assertEqual(len(json.load(tar.extractfile("card_db.json"))["attacks"]), len(db["attacks"]))
            opp = models.as_kaggle_agent(models.HeuristicPolicy(db, deck))
            self.assertEqual(len(data.simulate_matches(tmp + "/agent/main.py", opp, 1)), 1)
