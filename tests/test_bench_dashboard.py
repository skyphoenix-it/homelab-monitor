"""Guard the capability-driven Benchmark Lab UI contract."""
from pathlib import Path
import unittest


HTML = (Path(__file__).resolve().parents[1] / "static" / "dashboard.html").read_text(
    encoding="utf-8")


class TestBenchmarkDashboard(unittest.TestCase):
    def test_target_and_repetition_controls_exist(self):
        for marker in ('id="bench-target"', 'id="bench-prompttokens"',
                       'id="bench-repetitions"', 'target_id:target.id'):
            self.assertIn(marker, HTML)

    def test_fixed_runtime_disclosure_is_explicit(self):
        self.assertIn('no context sweep, VRAM-fit ceiling or recommended context is inferred', HTML)
        self.assertIn("characters_per_second", HTML)
        self.assertIn('Run evidence', HTML)

    def test_models_without_size_are_not_silently_hidden(self):
        start = HTML.index("function isBenchmarkable")
        body = HTML[start:HTML.index("function fitPill", start)]
        self.assertNotIn("size_gb", body)


if __name__ == "__main__":
    unittest.main()
