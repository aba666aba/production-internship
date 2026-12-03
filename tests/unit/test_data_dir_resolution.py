"""`src.config._resolve_data_dir()` 的回归测试。

为什么必须有：这个函数错过两次，而且**失败是静默的** —— 找不到数据目录不报错，
只让界面显示"向量库：0 篇文档 / 缺失"，而索引其实好端端躺在仓库里。实测踩过：

1. 只判"目录存在" → 本机残留的空 ``<包根>/data/`` 先被命中，真实索引被忽略；
2. 候选顺序写死 → 包布局一变（``code/`` 被收进交付子目录）就选错层级。

做法：把**真实的 `src/config.py` 复制进临时目录布局**，再用子进程导入它 ——
`_resolve_data_dir` 的候选路径来自模块级 `BASE_DIR`（进程内不能重绑），只有换位置导入
才能真正测到"换布局"这件事。注意探针的 `sys.path` 只能指向临时布局，
否则导入到的是真仓库的 config（第一版就踩了这个坑，四个用例全挂）。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"      # <仓库>/src
REAL_CONFIG = SRC / "config.py"

PROBE = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {src!r})
    from src.config import DATA_DIR, VECTORSTORE_DIR, RAW_DIR
    print(f"{{DATA_DIR}}|{{VECTORSTORE_DIR.is_dir()}}|{{len(list(RAW_DIR.glob('*.pdf')))}}")
    """
)


def _make_repo(root: Path, *, repo_data: dict[str, bool], sibling_data: dict[str, bool]) -> Path:
    """在 ``root`` 下搭出 ``code/src``（含真实 config.py）+ 两种 data 目录。"""
    repo = root / "code"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    shutil.copyfile(REAL_CONFIG, repo / "src" / "config.py")   # 用真实实现，不放桩

    for base, spec in ((repo / "data", repo_data), (root / "data", sibling_data)):
        if spec.get("vectorstore"):
            (base / "vectorstore").mkdir(parents=True, exist_ok=True)
            (base / "vectorstore" / "meta.json").write_text("{}", encoding="utf-8")
        if spec.get("raw"):
            (base / "raw").mkdir(parents=True, exist_ok=True)
            (base / "raw" / "p.pdf").write_text("pdf", encoding="utf-8")
        if spec.get("empty"):
            base.mkdir(parents=True, exist_ok=True)
    return repo


def _probe(repo: Path, env: dict[str, str] | None = None) -> tuple[Path, bool, int]:
    """在临时布局里导入 config，返回 (DATA_DIR, 是否有索引, PDF 数)。

    子进程环境会**剔掉 SR_DATA_DIR / DSH_DATA_DIR**：否则外部设置了这两个变量时，
    整套"按布局探测"的用例都会被环境变量短路，测不到真正的探测逻辑。
    """
    import os

    child_env = {k: v for k, v in os.environ.items()
                 if k not in ("SR_DATA_DIR", "DSH_DATA_DIR")}
    if env:
        child_env.update(env)
    result = subprocess.run(
        [sys.executable, "-c", PROBE.format(src=str(repo))],
        cwd=str(repo), capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=120, env=child_env,
    )
    assert result.returncode == 0, f"探针执行失败：{result.stderr[-800:]}"
    data_dir, has_index, pdfs = result.stdout.strip().splitlines()[-1].split("|")
    return Path(data_dir), has_index == "True", int(pdfs)


class TestDataDirResolution:
    def test_prefers_repo_data_with_index(self, tmp_path: Path) -> None:
        """仓库内有索引、同级目录是空的 → 必须选仓库内那个（静默失败的那次就是这里）。"""
        repo = _make_repo(tmp_path, repo_data={"vectorstore": True, "raw": True},
                          sibling_data={"empty": True})
        data_dir, has_index, pdfs = _probe(repo)
        assert data_dir == repo / "data", f"选错数据目录：{data_dir}"
        assert has_index and pdfs == 1

    def test_ignores_empty_sibling_when_repo_data_absent(self, tmp_path: Path) -> None:
        """仓库内无 data、同级目录是空的 → 退回仓库内默认位置，不把空目录当数据目录。"""
        repo = _make_repo(tmp_path, repo_data={}, sibling_data={"empty": True})
        data_dir, has_index, pdfs = _probe(repo)
        assert data_dir == repo / "data"
        assert not has_index and pdfs == 0

    def test_sibling_data_still_supported(self, tmp_path: Path) -> None:
        """旧布局：数据在与仓库同级的 data/。"""
        repo = _make_repo(tmp_path, repo_data={}, sibling_data={"vectorstore": True, "raw": True})
        data_dir, has_index, pdfs = _probe(repo)
        assert data_dir == tmp_path / "data"
        assert has_index and pdfs == 1

    def test_nested_delivery_folder(self, tmp_path: Path) -> None:
        """交付布局：``<包根>/新建文件夹/code``，数据在包根 ``data/``。"""
        bundle = tmp_path / "新建文件夹"
        repo = _make_repo(bundle, repo_data={}, sibling_data={})
        vectorstore = tmp_path / "data" / "vectorstore"
        vectorstore.mkdir(parents=True)
        (vectorstore / "meta.json").write_text("{}", encoding="utf-8")
        data_dir, has_index, _ = _probe(repo)
        assert data_dir == tmp_path / "data"
        assert has_index

    def test_prefers_richer_candidate(self, tmp_path: Path) -> None:
        """两处都有 data 时，选"更像数据目录"的那个（含 vectorstore 得分更高）。"""
        repo = _make_repo(tmp_path, repo_data={"empty": True},
                          sibling_data={"vectorstore": True, "raw": True})
        data_dir, has_index, _ = _probe(repo)
        assert data_dir == tmp_path / "data"
        assert has_index


class TestEnvironmentOverride:
    """显式配置优先于自动探测 —— 容器部署（`/app/data`）依赖这一点。"""

    def test_env_var_wins_over_detection(self, tmp_path: Path) -> None:
        """仓库内有索引，但显式指定了别的目录 → 必须听环境变量。"""
        repo = _make_repo(tmp_path, repo_data={"vectorstore": True, "raw": True},
                          sibling_data={})
        explicit = tmp_path / "explicit"
        explicit.mkdir()
        data_dir, has_index, _ = _probe(repo, env={"SR_DATA_DIR": str(explicit)})
        assert data_dir == explicit, "环境变量没被优先采用"
        assert not has_index        # 显式目录里没有索引，这也说明它确实没去猜

    def test_container_layout_value_is_reused(self, tmp_path: Path) -> None:
        """容器里数据目录是 /app/data：显式给出时就该原样采用。"""
        repo = _make_repo(tmp_path, repo_data={"vectorstore": True}, sibling_data={})
        data_dir, _, _ = _probe(repo, env={"SR_DATA_DIR": "/app/data"})
        assert str(data_dir).replace("\\", "/") == "/app/data"

    def test_dsh_data_dir_alias(self, tmp_path: Path) -> None:
        """兼容别名 DSH_DATA_DIR（早期版本用过这个名字）。"""
        repo = _make_repo(tmp_path, repo_data={}, sibling_data={})
        alias = tmp_path / "via-alias"
        alias.mkdir()
        data_dir, _, _ = _probe(repo, env={"DSH_DATA_DIR": str(alias)})
        assert data_dir == alias

    def test_blank_env_var_falls_back_to_detection(self, tmp_path: Path) -> None:
        """空字符串/空白不该被当成有效配置 —— 否则会把数据目录变成当前目录。"""
        repo = _make_repo(tmp_path, repo_data={"vectorstore": True, "raw": True},
                          sibling_data={})
        data_dir, has_index, _ = _probe(repo, env={"SR_DATA_DIR": "   "})
        assert data_dir == repo / "data"
        assert has_index


class TestRealWorkspace:
    def test_current_repo_resolves_to_its_own_data(self) -> None:
        """当前仓库的真实解析结果必须指向自身 data/ 且索引可读。

        注意：data/vectorstore 被 .gitignore 排除（可由语料重建），所以裸 clone / CI 上
        本来就没有索引。那种情况下这个用例没有可断言的对象，应当 skip 而不是失败；
        否则「测试是否通过」会取决于这台机器上跑没跑过 build_index。
        """
        from src.config import DATA_DIR

        index_dir = Path(DATA_DIR) / "vectorstore"
        if not index_dir.is_dir():
            import pytest

            pytest.skip("本机未构建向量索引（data/vectorstore 不入库），跳过真实工作区断言")

        assert Path(DATA_DIR).is_dir()
        assert index_dir.is_dir(), (
            "数据目录解析错位：索引在仓库 data/ 下却没被选中，界面会显示「向量库缺失」"
        )
