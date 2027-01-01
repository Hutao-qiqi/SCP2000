"""Repository hygiene, AST integrity, regex-collision absence, PANELS.tsv, NOTICE, and tie-aware rank-centering tests."""
from __future__ import annotations

import ast
import csv
import importlib.util
import os
from pathlib import Path
import re
import subprocess
from typing import Iterable, List, Set, Tuple
import unittest

TEXT_EXTENSIONS: Tuple[str, ...] = (".py", ".tsv", ".md", ".json")
SKIP_DIRS: Set[str] = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".venv", "venv", "node_modules"}
SELF_EXCLUDE_BASENAMES: Set[str] = {"test_repo_hygiene.py"}

FORBIDDEN_COLLISION_SUBSTRINGS: Tuple[str, ...] = (
    "enzymk_direct",
    "kinask_direct",
    "Outsidk_direct",
    "activp_pathway",
    "writp_pathwayport",
    "negativp_pathwayfer",
    "wholp_pathwaycriptome",
    "genp_pathway",
    "purp_pathway",
    "preservk_direct",
    "zscork_direct",
)

FORBIDDEN_LEGACY_TYPO_SUBSTRINGS: Tuple[str, ...] = (
    "enzymkdir",
    "kdirhgnc",
    "wholp_pathway",
    "writp_pathway",
    "negativp_pathway",
)

WORD_COLLISION_RE = re.compile(
    r"[A-Za-z](?:k_direct|p_pathway|K_direct|P_pathway)"
    r"|(?:k_direct|p_pathway|K_direct|P_pathway)[A-Za-z]"
)
ALLOWED_COLLISION_CONTEXT_RE = re.compile(r"\bd[kK]_direct\b")
CJK_FULLWIDTH_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

FORBIDDEN_PY_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("stale_user_tag", re.compile(r"#\s*user\s+11-24")),
    ("hardcoded_opt_miniforge3", re.compile(r"/opt/miniforge3")),
    ("broken_plus_concat", re.compile(r"\s\+\s\s\+\s")),
    ("broken_lib_py_import", re.compile(r"from\s+lib\.py\s+import\s+fs")),
)


def _iter_files(root: Path, extensions: Tuple[str, ...] = TEXT_EXTENSIONS) -> Iterable[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fname in sorted(filenames):
            p = Path(dirpath) / fname
            if p.suffix.lower() in extensions:
                yield p


def _iter_tracked_py_files(root: Path) -> List[Path]:
    if (root / ".git").exists():
        try:
            out = subprocess.check_output(
                ["git", "-C", str(root), "ls-files", "*.py"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            paths = [root / rel for rel in out.splitlines() if rel.strip()]
            existing = sorted(p for p in paths if p.is_file())
            if existing:
                return existing
        except (OSError, subprocess.SubprocessError):
            pass
    return list(_iter_files(root, extensions=(".py",)))


class TestRepoHygiene(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parents[1]

    def test_all_python_files_ast_parse(self) -> None:
        errors: List[str] = []
        count = 0
        for py_path in _iter_files(self.repo_root, extensions=(".py",)):
            count += 1
            try:
                ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            except SyntaxError as exc:
                errors.append(f"{py_path.relative_to(self.repo_root)}:{exc.lineno}: {exc.msg}")
        self.assertGreaterEqual(count, 270)
        self.assertEqual(errors, [], "\n".join(errors))

    def test_zero_regex_word_collisions(self) -> None:
        hits: List[str] = []
        for path in _iter_files(self.repo_root, extensions=TEXT_EXTENSIONS):
            if path.name in SELF_EXCLUDE_BASENAMES:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            rel = path.relative_to(self.repo_root)
            for lineno, line in enumerate(text.splitlines(), start=1):
                for bad in FORBIDDEN_COLLISION_SUBSTRINGS:
                    if bad in line:
                        hits.append(f"{rel}:{lineno}: forbidden substring {bad!r}")
                scrubbed = ALLOWED_COLLISION_CONTEXT_RE.sub("", line)
                for m in WORD_COLLISION_RE.finditer(scrubbed):
                    hits.append(f"{rel}:{lineno}: boundary collision {m.group(0)!r}")
        self.assertEqual(hits, [], "\n".join(hits))

    def test_zero_legacy_typo_substrings_in_tracked_python(self) -> None:
        hits: List[str] = []
        for py_path in _iter_tracked_py_files(self.repo_root):
            if py_path.name in SELF_EXCLUDE_BASENAMES:
                continue
            text = py_path.read_text(encoding="utf-8", errors="replace")
            rel = py_path.relative_to(self.repo_root)
            for lineno, line in enumerate(text.splitlines(), start=1):
                for bad in FORBIDDEN_LEGACY_TYPO_SUBSTRINGS:
                    if bad in line:
                        hits.append(f"{rel}:{lineno}: legacy typo substring {bad!r}")
        self.assertEqual(hits, [], "\n".join(hits))

    def test_zero_unguarded_np_trapz_calls(self) -> None:
        hits: List[str] = []
        for py_path in _iter_tracked_py_files(self.repo_root):
            if py_path.name in SELF_EXCLUDE_BASENAMES:
                continue
            text = py_path.read_text(encoding="utf-8", errors="replace")
            rel = py_path.relative_to(self.repo_root)
            for lineno, line in enumerate(text.splitlines(), start=1):
                if "np.trapz(" in line:
                    has_guard = (
                        'hasattr(np, "trapezoid")' in line
                        or "hasattr(np, 'trapezoid')" in line
                    )
                    if not has_guard:
                        hits.append(f"{rel}:{lineno}: unguarded np.trapz(): {line.strip()[:100]}")
        self.assertEqual(hits, [], "\n".join(hits))

    def test_zero_forbidden_patterns_and_cjk_in_python(self) -> None:
        hits: List[str] = []
        for py_path in _iter_files(self.repo_root, extensions=(".py",)):
            if py_path.name in SELF_EXCLUDE_BASENAMES:
                continue
            text = py_path.read_text(encoding="utf-8", errors="replace")
            rel = py_path.relative_to(self.repo_root)
            for lineno, line in enumerate(text.splitlines(), start=1):
                for label, pat in FORBIDDEN_PY_PATTERNS:
                    if pat.search(line):
                        hits.append(f"{rel}:{lineno}: [{label}] {line.strip()[:80]}")
                m_cjk = CJK_FULLWIDTH_RE.search(line)
                if m_cjk:
                    hits.append(f"{rel}:{lineno}: [cjk_fullwidth] {m_cjk.group(0)!r}")
        self.assertEqual(hits, [], "\n".join(hits))

    def test_panels_tsv_full_sha256_and_supplementary_tables(self) -> None:
        panels_path = self.repo_root / "PANELS.tsv"
        raw = panels_path.read_text(encoding="utf-8")
        self.assertNotIn("Paper2_Archive", raw)
        self.assertIsNone(CJK_FULLWIDTH_RE.search(raw), "PANELS.tsv must not contain CJK/full-width characters")

        with panels_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        active_rows = [r for r in rows if r.get("status") == "active"]
        self.assertGreaterEqual(len(active_rows), 402)

        bad_sha = [
            f"{r.get('panel_id')}: {r.get('sha256')!r}"
            for r in active_rows
            if not SHA256_HEX_RE.fullmatch((r.get("sha256") or "").strip())
        ]
        self.assertEqual(bad_sha, [], f"Active PANELS.tsv rows missing 64-char hex sha256: {bad_sha[:10]}")

        active_by_id = {r["panel_id"]: r for r in active_rows}
        for idx in range(1, 7):
            pid = f"Table_S{idx}"
            self.assertIn(pid, active_by_id, f"Missing active supplementary table entry {pid} in PANELS.tsv")
            entry = active_by_id[pid]
            self.assertEqual(entry.get("figure"), "SuppTables")
            self.assertEqual(entry.get("data_filename"), f"Table_S{idx}.xlsx")
            self.assertTrue(SHA256_HEX_RE.fullmatch((entry.get("sha256") or "").strip()))

    def test_all_figure_fs_calls_registered_and_active_in_panels_tsv(self) -> None:
        panels_path = self.repo_root / "PANELS.tsv"
        with panels_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        active_ids = {r["panel_id"] for r in rows if r.get("status") == "active"}
        all_status = {r["panel_id"]: r.get("status") for r in rows}

        figures_dir = self.repo_root / "figures"
        missing: List[str] = []
        seen_count = 0
        for py_path in sorted(figures_dir.rglob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            rel = py_path.relative_to(self.repo_root)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("table", "path")
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "fs"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    pid = node.args[0].value
                    seen_count += 1
                    if pid not in active_ids:
                        missing.append(
                            f"{rel}:{node.lineno}: fs.{node.func.attr}({pid!r}) status={all_status.get(pid)!r}"
                        )
        self.assertGreater(seen_count, 0)
        self.assertEqual(missing, [], "\n".join(missing))

    def test_notice_apache2_no_software_use_restrictions_and_sole_copyright(self) -> None:
        notice = (self.repo_root / "NOTICE").read_text(encoding="utf-8")
        self.assertIn("Shuye Liu", notice)
        self.assertIn("Software Copyright (c) 2026 Shuye Liu", notice)
        self.assertNotIn("commercial software", notice.lower())
        collapsed = re.sub(r"\s+", " ", notice)
        self.assertIsNone(
            re.search(
                r"All software[^.]*strictly for non-clinical academic research",
                collapsed,
                re.IGNORECASE,
            ),
            "NOTICE must not place a non-clinical academic research use-restriction on Apache-2.0 software",
        )

    def test_rank_centered_cols_matches_spearmanr_on_ties(self) -> None:
        try:
            import numpy as np
            from scipy.stats import spearmanr
        except ImportError as exc:
            self.skipTest(f"Scientific stack not installed in minimal environment: {exc}")

        target = self.repo_root / "analyses/fig1_atlas_benchmarks/cptac_dream_benchmark/code/01_evaluate_cptac_dream_main_table.py"
        spec = importlib.util.spec_from_file_location("cptac_dream_eval_mod", str(target))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = mod._rank_centered_cols

        x = np.array([[0.0, 2.0, 1.0], [0.0, 2.0, 1.0], [1.5, 2.0, 3.0], [1.5, 5.0, 3.0], [4.0, 5.0, 3.0], [4.0, 9.0, 7.0], [4.0, 9.0, np.nan]])
        y = np.array([[1.0, 0.0, 2.0], [0.0, 0.0, 2.0], [2.0, 1.0, 2.0], [2.0, 1.0, 5.0], [5.0, 1.0, 5.0], [3.0, 4.0, 9.0], [3.0, 4.0, np.nan]])
        mx = np.isfinite(x) & np.isfinite(y)
        nk = mx.sum(axis=0).astype(np.float64)
        rx, ry = fn(x, mx, nk), fn(y, mx, nk)
        for j in range(x.shape[1]):
            mask = np.isfinite(x[:, j]) & np.isfinite(y[:, j])
            a, b = rx[mask, j], ry[mask, j]
            corr = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            expected = float(spearmanr(x[mask, j], y[mask, j]).statistic)
            self.assertLess(abs(corr - expected), 1e-12)


    def _git_ls_files(self) -> list[str]:
        out = subprocess.check_output(
            ["git", "-C", str(self.repo_root), "ls-files"],
            text=True,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]

    def test_no_python_parents_exceeds_repo_depth(self) -> None:
        pat = re.compile(r"__file__[^\n]*\.parents\[(\d+)\]")
        bad: list[str] = []
        for rel in self._git_ls_files():
            if not rel.endswith(".py"):
                continue
            repo_depth = len(Path(rel).parts) - 1
            text = (self.repo_root / rel).read_text(encoding="utf-8", errors="ignore")
            for m in pat.finditer(text):
                n = int(m.group(1))
                if n > repo_depth:
                    bad.append(f"{rel}: parents[{n}] > repo_depth={repo_depth}")
        self.assertEqual(bad, [], f"Python files with parents[N] escaping repo root: {bad[:20]}")

    def test_no_analyses_code_sets_code_or_repo_root_to_parents3(self) -> None:
        pat = re.compile(r"\b(?:CODE_ROOT|REPO_ROOT)\s*=\s*Path\(__file__\)\.resolve\(\)\.parents\[3\]")
        bad: list[str] = []
        for rel in self._git_ls_files():
            parts = Path(rel).parts
            if len(parts) == 5 and parts[0] == "analyses" and parts[3] == "code" and rel.endswith(".py"):
                text = (self.repo_root / rel).read_text(encoding="utf-8", errors="ignore")
                if pat.search(text):
                    bad.append(rel)
        self.assertEqual(bad, [], f"analyses/<chapter>/<mod>/code/*.py setting CODE_ROOT/REPO_ROOT to parents[3]: {bad}")

    def test_no_python_references_reproduce_path_component(self) -> None:
        pat = re.compile(r"""(?:[/\\]|,\s*|/\s*)['"]reproduce['"](?:[/\\]|\s*[,)/])""")
        bad: list[str] = []
        for rel in self._git_ls_files():
            if not rel.endswith(".py") or rel == "tests/test_repo_hygiene.py":
                continue
            text = (self.repo_root / rel).read_text(encoding="utf-8", errors="ignore")
            if pat.search(text):
                bad.append(rel)
        self.assertEqual(bad, [], f"Python files referencing a 'reproduce' path component: {bad[:20]}")

    def test_panels_tsv_superseded_by_targets_exist(self) -> None:
        import csv
        panels_path = self.repo_root / "PANELS.tsv"
        with panels_path.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        panel_ids = {r["panel_id"] for r in rows}
        stale = [
            (r["panel_id"], r["superseded_by"])
            for r in rows
            if r.get("superseded_by") and r["superseded_by"] not in panel_ids
        ]
        self.assertEqual(stale, [], f"PANELS.tsv has stale superseded_by targets: {stale}")

if __name__ == "__main__":
    unittest.main()
