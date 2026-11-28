import tempfile
import unittest
from pathlib import Path

from repo_docs_agent.index import MAX_BYTES, Index


class IndexTest(unittest.TestCase):
    def test_ranking_preserves_line_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "guide.md").write_text("# Setup\n\nDefault port is 7788.\n", encoding="utf-8")
            index = Index.from_folder(root)
            hit, = index.ranked("What is the default port?")
            self.assertEqual(hit.evidence.citation, "guide.md:3-3")
            self.assertEqual(hit.coverage, 1)
            self.assertEqual(index.ranked("unrelated"), [])

    def test_index_excludes_hidden_large_and_outside_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            secret = root.parent / "private.txt"
            secret.write_text("private", encoding="utf-8")
            (root / "linked.md").symlink_to(secret)
            (root / "linked_dir").symlink_to(root.parent, target_is_directory=True)
            (root / ".hidden.md").touch()
            (root / "large.md").write_bytes(b"x" * (MAX_BYTES + 1))
            (root / "binary.txt").write_bytes(b"x\0y")
            (root / "valid.md").write_text("visible", encoding="utf-8")
            self.assertEqual(list(Index.from_folder(root).documents), ["valid.md"])

    def test_unique_basename_and_ambiguous_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("api", "cli"):
                (root / folder).mkdir()
                (root / folder / "setup.md").touch()
            (root / "api" / "reference.md").touch()
            index = Index.from_folder(root)
            self.assertEqual(index.explicit_file("see reference.md"), "api/reference.md")
            self.assertEqual(index.explicit_file("see api/setup.md"), "api/setup.md")
            self.assertEqual(index.explicit_file("see setup.md"), "setup.md")
