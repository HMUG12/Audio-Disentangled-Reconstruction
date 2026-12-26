"""ADR 框架测试配置。"""

import sys
from pathlib import Path

# 添加 src 到路径
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import pytest


def pytest_addoption(parser):
    """注册自定义 CLI 选项。"""
    parser.addoption(
        "--run-asr",
        action="store_true",
        default=False,
        help="运行 ASR 真实推理测试 (会下载 faster-whisper 模型)",
    )
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="运行所有耗时 > 5s 的测试",
    )
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="运行需真实服务/引擎/外部依赖的集成测试",
    )


def pytest_collection_modifyitems(config, items):
    """复审 #12: 真正消费 --run-slow / --run-integration / --run-asr。

    带 slow / integration / asr marker 的用例默认跳过, 显式传对应开关才运行。
    """
    skip_slow = not config.getoption("--run-slow")
    skip_integ = not config.getoption("--run-integration")
    skip_asr = not config.getoption("--run-asr")
    if not (skip_slow or skip_integ or skip_asr):
        return
    for item in items:
        if skip_slow and item.get_closest_marker("slow"):
            item.add_marker(pytest.mark.skip(reason="slow: 需 --run-slow"))
        if skip_integ and item.get_closest_marker("integration"):
            item.add_marker(pytest.mark.skip(reason="integration: 需 --run-integration"))
        if skip_asr and (item.get_closest_marker("asr")
                         or item.get_closest_marker("slow_asr")):
            item.add_marker(pytest.mark.skip(reason="asr: 需 --run-asr"))


# 会话首次隔离时快照分块键的原始环境, 之后用于复位被直写污染的值
_SESSION_TUNE_ENV: dict[str, str | None] | None = None


@pytest.fixture(autouse=True)
def _isolate_runtime(monkeypatch):
    """Runtime 闭环会直写 os.environ: 全局默认只监控, 并隔离模块状态与分块键。
    test_runtime.py 自己的 fixture 会撤掉 ADR_RUNTIME_AUTOTUNE 以测试微调。"""
    import os
    from collections import deque

    from adr.core import runtime

    monkeypatch.setenv("ADR_RUNTIME_AUTOTUNE", "0")
    # 分块键按"本次会话启动时的环境"复位, 而不是按当前值:
    # GSVEngine() 构造会 policy.apply() 直写 os.environ (本机有 policy.json 时),
    # 若照抄当前值, 被污染的值会被 monkeypatch 还原并在后续测试里一直残留
    # (test_runtime 曾因此整组失败)。会话快照只取一次, 之后的直写一律抹掉。
    global _SESSION_TUNE_ENV
    if _SESSION_TUNE_ENV is None:
        _SESSION_TUNE_ENV = {k: os.environ.get(k) for k in runtime.TUNE_KEYS}
    for k in runtime.TUNE_KEYS:
        if _SESSION_TUNE_ENV.get(k) is None:
            monkeypatch.setenv(k, "x")   # 先 set 再 del: 让 monkeypatch 记下"原本不存在"
            monkeypatch.delenv(k)
        else:
            monkeypatch.setenv(k, _SESSION_TUNE_ENV[k])
    monkeypatch.setattr(runtime, "_samples", deque(maxlen=runtime.WINDOW))
    monkeypatch.setattr(runtime, "_events", deque(maxlen=20))
    monkeypatch.setattr(runtime, "_applied", {})
    monkeypatch.setattr(runtime, "_known_good", None)
    monkeypatch.setattr(runtime, "_frozen", False)
    # 建档路径会 try_schedule_profile: 全局置 done, 防测试里起真实后台采样;
    # test_idle_profile.py 自行重置为 idle
    from adr.models import gsv_engine
    monkeypatch.setattr(gsv_engine, "_PROFILE_STATE", "done")


@pytest.fixture(scope="session")
def root_dir() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def configs_dir() -> Path:
    return ROOT / "configs"


# ---------------------------------------------------------------------------
# 默认音素词典可用性 (CI 转绿, 2026-10-17 review)
# opencpop-extension.txt (607 音素) 位于 third_party/DiffSinger, 不入检出树 —
# ubuntu 干净检出下 load_default_phoneme_dict() 回退到 6 特殊 token。
# 依赖真实词典内容的测试用 HAS_DEFAULT_DICT 做跳过守卫; 本地/全量环境照常跑。
# ---------------------------------------------------------------------------

def _default_dict_ready() -> tuple[bool, str]:
    """返回 (是否可用, 不可用原因)。异常不再静默吞掉, 跳过时能看出是缺词典还是加载报错。"""
    try:
        from adr.data.phoneme_dict import load_default_phoneme_dict

        size = load_default_phoneme_dict().vocab_size
        if size > 6:
            return True, ""
        return False, f"词典只有 {size} 个 token (缺 third_party/DiffSinger 词表)"
    except Exception as e:  # noqa: BLE001 — 原因写进 skip 文案, 不静默
        return False, f"加载音素词典失败: {type(e).__name__}: {e}"


HAS_DEFAULT_DICT, _DICT_REASON = _default_dict_ready()


@pytest.fixture
def requires_default_dict():
    """依赖真实音素词典的测试守卫: 词典缺失时跳过并说明原因。"""
    if not HAS_DEFAULT_DICT:
        pytest.skip(f"默认音素词典不可用 ({_DICT_REASON}), "
                    "third_party/DiffSinger 不入库, 干净检出下属预期")


@pytest.fixture
def default_config():
    """加载默认配置。"""
    from adr.core import load_config

    return load_config(preset="default")
