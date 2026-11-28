import os
import tempfile
import unittest

import numpy as np

from pipeline import context, store


class ResumeTests(unittest.TestCase):
    def page(self, status, sha="h"):
        return {"version": store.VERSION, "sha256": sha, "status": status}

    def test_actions(self):
        ra = store.resume_action
        self.assertEqual(ra(None, "h", False), store.TRANSLATE)
        self.assertEqual(ra(self.page(store.RENDERED, sha="old"), "h", True), store.TRANSLATE)
        self.assertEqual(ra(self.page(store.FAILED), "h", False), store.TRANSLATE)
        self.assertEqual(ra(self.page(store.NO_TEXT), "h", False), store.SKIP)
        self.assertEqual(ra(self.page(store.TRANSLATED), "h", False), store.RENDER)
        self.assertEqual(ra(self.page(store.RENDERED), "h", False), store.RENDER)
        self.assertEqual(ra(self.page(store.RENDERED), "h", True), store.SKIP)
        self.assertEqual(ra(self.page(store.RENDERED), "h", True, force=True), store.TRANSLATE)
        self.assertEqual(ra(self.page(store.RENDERED), "h", True, rerender=True), store.RENDER)
        self.assertEqual(ra(None, "h", False, rerender=True), store.SKIP)
        self.assertEqual(ra(self.page(store.NO_TEXT), "h", False, rerender=True), store.RENDER)
        self.assertEqual(ra(self.page(store.FAILED), "h", False, rerender=True), store.SKIP)

    def test_natural_sort(self):
        names = ["a_p10.jpg", "a_p2.jpg", "a_p1.jpg"]
        self.assertEqual(sorted(names, key=store.natural_key), ["a_p1.jpg", "a_p2.jpg", "a_p10.jpg"])

    def test_atomic_save_and_unit_roundtrip(self):
        unit = {"id": 1, "origin": "koharu", "box": [0, 0, 3, 2], "bubble": None, "panel": 0,
                "source": "あ", "translation": "啊", "type": "dialogue",
                "mask": np.array([[1, 0, 1], [0, 1, 0]], bool), "stroke": np.zeros((2, 3), bool)}
        with tempfile.TemporaryDirectory() as d:
            path = store.json_path(d, "p1")
            store.save_page(path, {"version": store.VERSION, "units": store.dump_units([unit])})
            self.assertFalse(os.path.exists(path + ".tmp"))
            back = store.load_units(store.load_page(path)["units"])[0]
            self.assertTrue(np.array_equal(back["mask"], unit["mask"]))
            self.assertEqual(back["translation"], "啊")
            with open(path, "w", encoding="utf-8") as f:
                f.write("{半截")
            self.assertIsNone(store.load_page(path))


class ContextTests(unittest.TestCase):
    def write_page(self, d, stem, status, units, additions=()):
        store.save_page(store.json_path(d, stem), {
            "version": store.VERSION, "status": status, "units": units,
            "glossary_additions": list(additions)})

    def test_only_previous_pages_feed_context(self):
        with tempfile.TemporaryDirectory() as d:
            self.write_page(d, "p1", store.RENDERED, [{"source": "姉", "translation": "姐姐"}],
                            [{"source": "タロ", "target": "太郎"}])
            self.write_page(d, "p2", store.FAILED, [{"source": "x", "translation": "坏"}])
            self.write_page(d, "p4", store.RENDERED, [{"source": "未来", "translation": "未来页"}],
                            [{"source": "ハナ", "target": "花子"}])
            prev = context.previous_pages(d, ["p1", "p2", "p3", "p4"], "p3")
            self.assertEqual([s for s, _ in prev], ["p1"])
            cfg = context.load_series_config(d)
            text = context.build_context_prompt(cfg, prev)
            self.assertIn("タロ → 太郎", text)
            self.assertIn("姉 → 姐姐", text)
            self.assertNotIn("花子", text)
            self.assertNotIn("坏", text)

    def test_series_yaml_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "series.yaml"), "w", encoding="utf-8") as f:
                f.write("glossary:\n  タロ: 小太郎\nskip_words: [長女]\nnotes: 日常\n")
            cfg = context.load_series_config(d)
            self.assertEqual(cfg["skip_words"], {"長女"})
            self.assertTrue(context.is_skip_word("「長女」", cfg["skip_words"]))
            prev = [("p1", {"glossary_additions": [{"source": "タロ", "target": "太郎"}]})]
            self.assertIn("タロ → 小太郎", context.build_context_prompt(cfg, prev))

    def test_defaults_without_yaml(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = context.load_series_config(d)
            self.assertIn("三女", cfg["skip_words"])
            self.assertEqual(context.build_context_prompt(cfg, []), "")


if __name__ == "__main__":
    unittest.main()
