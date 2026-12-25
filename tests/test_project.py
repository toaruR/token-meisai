import os
import tempfile
import unittest
from pathlib import Path

import helpers  # noqa: F401

from token_meisai import project


class ProjectTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.repo = self.root / "repo"
        (self.repo / ".git").mkdir(parents=True)

    def same(self, actual, expected):
        self.assertEqual(project.key(actual), project.key(str(expected)))

    def test_windows_paths_compare_without_case(self):
        self.assertEqual(project.key("D:\\Work\\App\\"), project.key("d:/work/app"))
        self.assertEqual(project.key("\\\\?\\D:\\Work"), project.key("d:/work"))
        self.assertEqual(project.clean("D:\\"), "D:/")
        self.assertNotEqual(project.key("/home/App"), project.key("/home/app"))

    def test_worktree_joins_main_and_submodule_does_not(self):
        for name, git_dir in (("tree", "worktrees/tree"), ("module", "modules/module")):
            (self.repo / ".git" / git_dir).mkdir(parents=True)
            (self.root / name).mkdir()
            (self.root / name / ".git").write_text(f"gitdir: {self.repo / '.git' / git_dir}\n")
        self.same(project.resolve(str(self.root / "tree"), []), self.repo)
        self.same(project.resolve(str(self.root / "module"), []), self.root / "module")

    def test_missing_folder_uses_deepest_candidate(self):
        gone = self.repo / "nested" / "gone"
        self.same(project.resolve(str(gone), []), self.repo)
        self.same(project.resolve(str(gone), [str(self.repo / "nested")]), self.repo / "nested")
        self.same(project.resolve(str(self.root / "repository"), [str(self.repo)]), self.root / "repository")

    def test_folder_without_git_is_its_own_project(self):
        folder = self.root / "plain"
        folder.mkdir()
        self.same(project.resolve(str(folder), [str(self.root)]), folder)

    @unittest.skipUnless(os.name == "nt", "Windows のみ")
    def test_wsl_path_is_not_looked_up(self):
        path = "\\\\wsl.localhost\\none\\home\\me\\app"
        self.assertEqual(project.resolve(path, []), "//wsl.localhost/none/home/me/app")


if __name__ == "__main__":
    unittest.main()
