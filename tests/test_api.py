import tempfile
import unittest

from fastapi.testclient import TestClient

from data.demo import make_demo
from service.app import create_app
from service.bundle import build_bundle, save_bundle


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.bundle = build_bundle(*make_demo(), source="demo")
        save_bundle(cls.bundle, cls.folder.name)
        cls.client_context = TestClient(create_app(cls.folder.name))
        cls.client = cls.client_context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_context.__exit__(None, None, None)
        cls.folder.cleanup()

    def test_health_reports_the_loaded_model(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["model"]["model"], "v1_baseline")
        self.assertEqual(body["model"]["items"], 60)

    def test_recommend_known_user_returns_unseen_items(self):
        user = self.bundle.data.users[0]
        body = self.client.get(f"/recommend/{user}", params={"k": 7}).json()
        self.assertTrue(body["known_user"])
        self.assertEqual(len(body["items"]), 7)
        seen = {self.bundle.data.items[i] for i in self.bundle.data.seen[user]}
        self.assertTrue({item["item_id"] for item in body["items"]}.isdisjoint(seen))
        scores = [item["score"] for item in body["items"]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_recommend_unknown_user_uses_fallback(self):
        body = self.client.get("/recommend/never-seen").json()
        self.assertFalse(body["known_user"])
        self.assertEqual(len(body["items"]), 10)

    def test_similar_known_and_unknown_items(self):
        body = self.client.get("/similar/5", params={"k": 3}).json()
        self.assertEqual(body["item_id"], "5")
        self.assertLessEqual(len(body["items"]), 3)
        self.assertNotIn("5", [item["item_id"] for item in body["items"]])
        self.assertEqual(self.client.get("/similar/does-not-exist").status_code, 404)

    def test_k_is_validated(self):
        for k in (0, 101, "many"):
            self.assertEqual(self.client.get("/recommend/u1", params={"k": k}).status_code, 422)

    def test_metrics_count_requests_by_route_template(self):
        self.client.get("/recommend/metrics-user")
        text = self.client.get("/metrics").text
        self.assertIn('route="/recommend/{user_id}"', text)
        self.assertNotIn("metrics-user", text)
        self.assertIn('recsys_fallbacks_total{kind="popularity"}', text)
        self.assertIn('recsys_model_info{model="v1_baseline"', text)


class StartupTest(unittest.TestCase):
    def test_service_refuses_to_start_without_a_bundle(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaises(FileNotFoundError),
            TestClient(create_app(folder)),
        ):
            pass


if __name__ == "__main__":
    unittest.main()
