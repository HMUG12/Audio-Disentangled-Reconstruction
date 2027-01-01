"""文档中心 API 回归 (2026-11-14 深审 A1/A6 补测)。

覆盖四件事:
1. 白名单内全部篇章在源码树里可读 (文档改名/移路径会在这里红, 而不是装完才发现)
2. 非白名单 slug 一律 404, 不做路径穿越
3. 安装包漏拷 docs/ 时 /check 必须给出 local=0 的可识别信号, 而不是"已是最新"
4. 双语文档与模糊搜索: 白名单每篇都有中英两版, 拼错/中文短句也能命中
"""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from adr.server import docs_api
from adr.server.app import create_app
from adr.server.docs_api import DOC_CATALOG, SUGGEST_SLUGS


class _Engine:
    sr = 32000


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("ADR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ADR_TTS_CACHE", "0")
    monkeypatch.delenv("ADR_TTS_API_KEY", raising=False)
    monkeypatch.delenv("ADR_ALLOW_QUERY_API_KEY", raising=False)
    return TestClient(create_app(engine=_Engine()))


def test_index_lists_whole_whitelist(client):
    r = client.get("/api/adr/v1/docs")
    assert r.status_code == 200
    body = r.json()
    assert {d["slug"] for d in body["docs"]} == set(DOC_CATALOG)
    for d in body["docs"]:
        assert d["title"] and d["group"] and d["summary"]
        assert d["bytes"] > 0
    assert body["online"] is True


def test_every_slug_reads_locally(client):
    for slug in sorted(DOC_CATALOG):
        r = client.get(f"/api/adr/v1/docs/{slug}")
        assert r.status_code == 200
        body = r.json()
        assert body["slug"] == slug
        assert body["source"] == "local"
        assert body["markdown"].strip()
        assert body["title"].strip()


def test_packaging_whitelists_match_catalog():
    """打包三处白名单必须与 DOC_CATALOG 同源 (漏拷 = 装完文档中心缺篇)。"""
    repo = Path(__file__).resolve().parent.parent
    rels = {p.replace("\\", "/") for e in DOC_CATALOG.values() for p in e.paths.values()}
    runtime = (repo / "scripts" / "build_runtime.ps1").read_text(encoding="utf-8")
    dockerfile = (repo / "docker" / "Dockerfile").read_text(encoding="utf-8")
    ignores = (repo / ".dockerignore").read_text(encoding="utf-8")
    for rel in rels:
        sub = rel.removeprefix("docs/")
        assert sub.replace("/", "\\") in runtime, f"build_runtime.ps1 缺 docs/{sub}"
        assert rel in dockerfile, f"Dockerfile 缺 docs/{rel}"
        assert "!" + rel in ignores, f".dockerignore 缺 !docs/{rel}"


@pytest.mark.parametrize("slug", ["nope", "..%2FREADME.md", "README", "docs"])
def test_unknown_or_traversal_slug_is_404(client, slug):
    assert client.get(f"/api/adr/v1/docs/{slug}").status_code == 404


def test_check_degrades_to_offline(monkeypatch, client):
    """官方仓库不可达 → online=False + error, 绝不抛 500。"""
    monkeypatch.setenv("ADR_DOCS_ONLINE_BASE", "http://127.0.0.1:9/")
    r = client.get("/api/adr/v1/docs/check")
    assert r.status_code == 200
    body = r.json()
    assert body["online"] is False
    assert body["updates"] == []
    # 提前在断网处返回, local 只统计到已读到的篇数 (1..8), 不是全量
    assert 1 <= body["local"] <= len(DOC_CATALOG)
    assert body["error"]


def test_check_reports_missing_bundled_docs(monkeypatch, tmp_path, client):
    """「装完没有文档」的可识别信号 (深审 A1): local=0, 前端据此提示未随包。"""
    monkeypatch.setattr(docs_api, "REPO", tmp_path)
    body = client.get("/api/adr/v1/docs/check").json()
    assert body["local"] == 0
    assert body["checked"] == 0
    assert body["updates"] == []
    # 索引同样应为空, 而不是报错
    assert client.get("/api/adr/v1/docs").json()["docs"] == []


def test_index_english_all_bilingual(client):
    """英文索引: 白名单每篇都必须有英文原文 (否则中英切换会静默回落)。"""
    body = client.get("/api/adr/v1/docs?lang=en").json()
    assert body["lang"] == "en"
    by = {d["slug"]: d for d in body["docs"]}
    assert set(by) == set(DOC_CATALOG)
    for slug in DOC_CATALOG:
        assert by[slug]["lang"] == "en" and by[slug]["fallback"] is False
    # 分组名跟界面语言走, 不跟文档实际语言走
    assert by["troubleshooting"]["group"] == "Guides"


def test_read_doc_lang_switches(client):
    en = client.get("/api/adr/v1/docs/guide", params={"lang": "en"}).json()
    assert en["lang"] == "en" and en["fallback"] is False and en["markdown"].strip()
    zh = client.get("/api/adr/v1/docs/guide", params={"lang": "zh"}).json()
    assert zh["lang"] == "zh" and zh["fallback"] is False and zh["markdown"].strip()
    # 无法识别的语言按中文处理, 而不是 500
    other = client.get("/api/adr/v1/docs/guide", params={"lang": "fr"}).json()
    assert other["lang"] == "zh" and other["fallback"] is False


def test_search_fuzzy_english_and_chinese(client):
    en = client.get("/api/adr/v1/docs/search",
                    params={"q": "troubleshoot", "lang": "en"}).json()
    assert en["results"] and en["results"][0]["slug"] == "troubleshooting"
    assert en["results"][0]["score"] > 0

    zh = client.get("/api/adr/v1/docs/search", params={"q": "显存不足"}).json()
    assert zh["results"]
    assert zh["results"][0]["slug"] == "troubleshooting"

    blank = client.get("/api/adr/v1/docs/search", params={"q": "  "}).json()
    assert blank["results"] == []
    assert blank["suggestions"] == list(SUGGEST_SLUGS)


def test_search_finds_settings_tutorial(client):
    """新手教程必须能被常见关键词搜到 (设置/麦克风/端口/密钥)。"""
    body = client.get("/api/adr/v1/docs/search", params={"q": "设置"}).json()
    assert body["results"] and body["results"][0]["slug"] == "settings"
    for q in ("麦克风", "端口", "API Key"):
        slugs = {r["slug"] for r in
                 client.get("/api/adr/v1/docs/search", params={"q": q}).json()["results"]}
        assert "settings" in slugs, q


def test_search_no_match_returns_empty_not_error(client):
    body = client.get("/api/adr/v1/docs/search", params={"q": "zzzzzz"}).json()
    assert body["results"] == []
    # 结果数量受 limit 约束, 且非法 limit 不炸
    assert len(client.get("/api/adr/v1/docs/search",
                          params={"q": "文档", "limit": 1}).json()["results"]) <= 1
