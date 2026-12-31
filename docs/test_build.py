"""Check which Markdown sources can enter the public handbook."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import build


class HandbookTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.docs = root / "docs"
        self.src = root / "staged"
        for path in ("docs/internal/notes.md", "benchmarks/results.md", "docs/draft.md"):
            file = root / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text("Unpublished")
        self.summary = self.docs / "SUMMARY.md"
        self.summary.write_text("- [Guide](guide.md)")
        self.guide = self.docs / "guide.md"
        self.guide.write_text("# Guide")
        paths = patch.multiple(build, ROOT=root, DOCS=self.docs)
        paths.start()
        self.addCleanup(paths.stop)

    def test_only_listed_chapters_are_staged(self):
        build.stage(self.src)
        files = {p.relative_to(self.src).as_posix() for p in self.src.rglob("*.md")}
        self.assertEqual(files, {"SUMMARY.md", "docs/guide.md"})

    def test_internal_chapter_is_rejected(self):
        for target in ("internal/notes.md", "../benchmarks/results.md"):
            with self.subTest(target=target):
                self.summary.write_text(f"- [Notes]({target})")
                with self.assertRaisesRegex(SystemExit, "Development material"):
                    build.stage(self.src)

    def test_internal_link_is_rejected(self):
        self.guide.write_text("[Notes](../docs/internal/notes.md#details)")
        with self.assertRaisesRegex(SystemExit, "Development material"):
            build.stage(self.src)


if __name__ == "__main__":
    unittest.main()
