import json
import tempfile
import unittest
from pathlib import Path

from data.demo import make_demo
from service.bundle import MANIFEST_FILE, build_bundle, load_bundle, save_bundle


class BundleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = build_bundle(*make_demo(), source="demo")

    def test_metadata_describes_the_training_slice(self):
        meta = self.bundle.metadata
        self.assertEqual(meta["model"], "v1_baseline")
        self.assertEqual(meta["source"], "demo")
        self.assertEqual(meta["items"], 60)
        self.assertLess(meta["train_events"], 400)

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            save_bundle(self.bundle, folder)
            loaded = load_bundle(folder)
            user = loaded.data.users[0]
            self.assertEqual(loaded.recommend(user, 5), self.bundle.recommend(user, 5))
            self.assertEqual(loaded.metadata, self.bundle.metadata)

    def test_tampered_bundle_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            target = save_bundle(self.bundle, folder)
            with target.open("ab") as handle:
                handle.write(b"x")
            with self.assertRaises(ValueError):
                load_bundle(folder)

    def test_missing_manifest_and_wrong_format_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                load_bundle(folder)
            save_bundle(self.bundle, folder)
            manifest = Path(folder) / MANIFEST_FILE
            data = json.loads(manifest.read_text())
            data["format_version"] = 99
            manifest.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_bundle(folder)

    def test_recommendations_skip_seen_items_and_fall_back_for_new_users(self):
        user = self.bundle.data.users[0]
        known, items = self.bundle.recommend(user, 10)
        self.assertTrue(known)
        self.assertEqual(len(items), 10)
        self.assertTrue({i for i, _ in items}.isdisjoint(self.bundle.data.seen[user]))
        known, items = self.bundle.recommend("nobody", 5)
        self.assertFalse(known)
        self.assertEqual(len(items), 5)

    def test_similar_items_exclude_the_query_item(self):
        item = self.bundle.data.items[self.bundle.data.histories[self.bundle.data.users[0]][0]]
        strategy, items = self.bundle.similar(item, 5)
        self.assertEqual(strategy, "collaborative")
        self.assertTrue(items)
        self.assertNotIn(self.bundle.data.item_index[item], [i for i, _ in items])
        scores = [score for _, score in items]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_cold_item_uses_its_category(self):
        data = self.bundle.data
        cold = [i for i in range(len(data.items)) if data.popularity[i] == 0]
        self.assertTrue(cold, "demo split should leave items without training events")
        strategy, items = self.bundle.similar(data.items[cold[0]], 5)
        self.assertEqual(strategy, "category_fallback")
        for index, _ in items:
            self.assertEqual(data.item_categories[index], data.item_categories[cold[0]])


if __name__ == "__main__":
    unittest.main()
