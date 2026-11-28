import unittest

try:
    from src.core.rendering import apply_kinsoku
except Exception:  # 渲染器依赖（freetype 等）只装在后端 venv 里
    apply_kinsoku = None


@unittest.skipIf(apply_kinsoku is None, "需要后端 venv 的渲染器依赖")
class KinsokuTests(unittest.TestCase):
    def test_closing_punctuation_hangs_on_previous_line(self):
        lines, _ = apply_kinsoku(["……怎么了", "？这么突然", "。"], {1, 2})
        self.assertEqual(lines, ["……怎么了？", "这么突然。"])

    def test_opening_bracket_moves_to_next_line(self):
        lines, _ = apply_kinsoku(["称呼…「", "哥哥」"], {1})
        self.assertEqual(lines, ["称呼…", "「哥哥」"])

    def test_paragraph_breaks_untouched(self):
        lines, _ = apply_kinsoku(["好", "。后面"], set())
        self.assertEqual(lines, ["好", "。后面"])

    def test_long_punctuation_run_kept(self):
        lines, _ = apply_kinsoku(["什么", "？？？"], {1})
        self.assertEqual(lines, ["什么", "？？？"])

    def test_widths_follow_characters(self):
        lines, widths = apply_kinsoku(["ab", "!c"], {1}, [[1, 2], [3, 4]])
        self.assertEqual(lines, ["ab!", "c"])
        self.assertEqual(widths, [[1, 2, 3], [4]])

    def test_horizontal_tag_lines_untouched(self):
        lines, _ = apply_kinsoku(["好", "<H>!?</H>啊"], {1})
        self.assertEqual(lines, ["好", "<H>!?</H>啊"])


if __name__ == "__main__":
    unittest.main()
