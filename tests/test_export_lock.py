"""导出的两种模型类型: 可训练源 (.adrvoice) vs 分发式锁定 (.adrmodel)。

覆盖:
- 分发式导出: 权重加密 (zip 内非明文) + 署名签名 + 必填作者
- 导入识别: 按包内 format 分派 (改后缀也能识别); 导入后 meta 写 locked/author
- 锁定限制: 禁止再导出 / 禁止换权 / 禁止回滚 / 禁止续训 / 禁止作为训练绑定目标
- 篡改拒绝: 改清单署名 → 验签失败; 改密文 + 重算哈希 → HMAC 校验失败
- 允许删除: 锁定档案仍可删除
"""
import json
import zipfile

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from adr.models import voice_library as vl
from adr.models import voice_package as vp


def _mk_wav(tmp_path, name="ref.wav"):
    p = tmp_path / name
    t = np.linspace(0, 4, 64000, endpoint=False, dtype="float32")
    sf.write(str(p), (0.3 * np.sin(2 * np.pi * 440 * t)).astype("float32"), 16000)
    return str(p)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(vl, "VOICES_DIR", tmp_path / "voices")
    monkeypatch.setattr(vp, "GSV_DIR", tmp_path / "gsv")
    monkeypatch.setattr(vp, "RVC_DIR", tmp_path / "rvc")
    monkeypatch.setattr("adr.models.gsv_engine.validate_weights_file",
                        lambda p: None)
    monkeypatch.setattr("adr.models.gsv_engine.try_schedule_profile",
                        lambda *a, **k: None)
    return tmp_path


def _mk_profile(tmp, name):
    ref = _mk_wav(tmp, f"{name}_ref.wav")
    gsv = tmp / "gsv"
    (gsv / "GPT_weights_v2").mkdir(parents=True, exist_ok=True)
    (gsv / "SoVITS_weights_v2").mkdir(parents=True, exist_ok=True)
    t2s = gsv / "GPT_weights_v2" / f"{name}.ckpt"
    vits = gsv / "SoVITS_weights_v2" / f"{name}.pth"
    t2s.write_bytes(b"T2S-PLAINTEXT" * 128)
    vits.write_bytes(b"VITS-PLAINTEXT" * 128)
    vl.save_voice(name, ref, prompt_text="你好",
                  t2s_weights=str(t2s), vits_weights=str(vits))
    return {"t2s": t2s, "vits": vits}


def test_distribution_roundtrip_locked(env):
    tmp = env
    _mk_profile(tmp, "分发音")
    pkg = vp.export_voice("分发音", str(tmp / "m.adrmodel"),
                          kind="distribution", author="作者甲")
    assert pkg.exists()
    with zipfile.ZipFile(pkg) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["format"] == vp.DIST_FORMAT
        assert manifest["author"] == "作者甲"
        assert "授权" in manifest["notice"]
        assert vp._verify_manifest(manifest)
        rels = [manifest["weights"][k] for k in manifest["weights"]]
        assert all(r.endswith(".enc") for r in rels)
        for r in rels:
            raw = zf.read(r)
            # 密文里不应出现明文标记
            assert b"PLAINTEXT" not in raw

    # 模拟把包发给别人: 原档案与权重删掉后导入
    vl.delete_voice("分发音", delete_weights=True)
    r = vp.import_voice(str(pkg))
    assert r["locked"] is True and r["author"] == "作者甲"
    meta = vl.load_voice("分发音")
    assert meta["locked"] is True and meta["model_kind"] == "distribution"
    assert meta["author"] == "作者甲"
    assert (tmp / "gsv" / "SoVITS_weights_v2" / "分发音.pth").read_bytes() == b"VITS-PLAINTEXT" * 128
    assert (tmp / "gsv" / "GPT_weights_v2" / "分发音.ckpt").read_bytes() == b"T2S-PLAINTEXT" * 128

    # 锁定: 禁止再导出 (两种类型)、禁止换权、禁止回滚
    with pytest.raises(ValueError, match="锁定"):
        vp.export_voice("分发音", str(tmp / "again.adrvoice"))
    with pytest.raises(ValueError, match="锁定"):
        vp.export_voice("分发音", str(tmp / "again.adrmodel"), kind="distribution",
                        author="作者甲")
    with pytest.raises(ValueError, match="锁定"):
        vl.bind_weights("分发音", str(tmp / "other.pth"))
    with pytest.raises(ValueError, match="锁定"):
        vl.rollback_voice("分发音")

    # 允许删除
    vl.delete_voice("分发音", delete_weights=True)
    assert "分发音" not in vl.list_voices()


def test_distribution_requires_author(env):
    _mk_profile(env, "无署名")
    with pytest.raises(ValueError, match="作者署名"):
        vp.export_voice("无署名", str(env / "x.adrmodel"), kind="distribution",
                        author="")


def test_source_export_carries_author_and_stays_unlocked(env):
    _mk_profile(env, "源音")
    pkg = vp.export_voice("源音", str(env / "src.adrvoice"), kind="source",
                          author="作者乙")
    with zipfile.ZipFile(pkg) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["format"] == vp.FORMAT
        assert manifest["model_kind"] == "source"
        assert manifest["author"] == "作者乙"
    vl.delete_voice("源音", delete_weights=True)
    r = vp.import_voice(str(pkg))
    assert "locked" not in r
    assert not vl.load_voice("源音").get("locked")


def test_distribution_detected_by_format_not_suffix(env):
    tmp = env
    _mk_profile(tmp, "改名音")
    pkg = vp.export_voice("改名音", str(tmp / "m.adrmodel"),
                          kind="distribution", author="作者丙")
    renamed = tmp / "renamed.adrvoice"     # 故意改成旧后缀
    renamed.write_bytes(pkg.read_bytes())
    vl.delete_voice("改名音", delete_weights=True)
    r = vp.import_voice(str(renamed))
    assert r["locked"] is True and r["author"] == "作者丙"


def _rewrite_zip(src, dst, edit):
    """复制 zip 并让 edit(name, data)->dict 修改指定成员。"""
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            data = edit(info.filename, data)
            zout.writestr(info.filename, data)


def test_distribution_tampered_author_rejected(env):
    tmp = env
    _mk_profile(tmp, "改署名")
    pkg = vp.export_voice("改署名", str(tmp / "good.adrmodel"),
                          kind="distribution", author="真作者")
    bad = tmp / "bad.adrmodel"

    def edit(name, data):
        if name == "manifest.json":
            m = json.loads(data)
            m["author"] = "假作者"
            return json.dumps(m, ensure_ascii=False).encode("utf-8")
        return data

    _rewrite_zip(pkg, bad, edit)
    vl.delete_voice("改署名", delete_weights=True)
    with pytest.raises(ValueError, match="署名"):
        vp.import_voice(str(bad))
    assert "改署名" not in vl.list_voices()


def test_distribution_tampered_weight_rejected_by_hmac(env):
    tmp = env
    _mk_profile(tmp, "改权重")
    pkg = vp.export_voice("改权重", str(tmp / "good.adrmodel"),
                          kind="distribution", author="作者丁")
    bad = tmp / "bad.adrmodel"
    state = {}

    def edit(name, data):
        if name == "manifest.json":
            return data
        if name.startswith("weights/") and name not in state:
            state[name] = True
            return bytes([data[0] ^ 0xFF]) + data[1:]
        return data

    _rewrite_zip(pkg, bad, edit)
    # 同时把被改密文的 sha256 更新进清单, 并用内置签名密钥重签 —— 模拟"形似合法的篡改"
    import hashlib
    with zipfile.ZipFile(bad) as zf:
        m = json.loads(zf.read("manifest.json"))
        for rel in list(m["integrity"]):
            if rel.startswith("weights/"):
                m["integrity"][rel] = hashlib.sha256(zf.read(rel)).hexdigest()
    m["signature"] = vp._sign_manifest(m)

    def edit2(name, data):
        if name == "manifest.json":
            return json.dumps(m, ensure_ascii=False).encode("utf-8")
        return data

    bad2 = tmp / "bad2.adrmodel"
    _rewrite_zip(bad, bad2, edit2)
    vl.delete_voice("改权重", delete_weights=True)
    with pytest.raises(ValueError, match="完整性校验失败"):
        vp.import_voice(str(bad2))


def test_locked_profile_blocks_train_resume_and_bind(env, monkeypatch):
    from adr.server import console

    tmp = env
    _mk_profile(tmp, "锁音")
    pkg = vp.export_voice("锁音", str(tmp / "m.adrmodel"),
                          kind="distribution", author="作者戊")
    vl.delete_voice("锁音", delete_weights=True)
    vp.import_voice(str(pkg))

    audio = tmp / "a.wav"
    _mk_wav(tmp, "a.wav")
    monkeypatch.setattr(console, "_resolve_upload_audio", lambda p: audio)
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as e1:
        console._prepare_train(console.TrainStartReq(
            audio_path=str(audio), resume_from="锁音"))
    assert e1.value.status_code == 400 and "锁定" in e1.value.detail
    with pytest.raises(HTTPException) as e2:
        console._prepare_train(console.TrainStartReq(
            audio_path=str(audio), bind_voice="锁音"))
    assert e2.value.status_code == 400 and "锁定" in e2.value.detail


def test_profiles_api_and_import_endpoint_expose_locked(env):
    from adr.server import create_app

    tmp = env
    _mk_profile(tmp, "接口音")
    pkg = vp.export_voice("接口音", str(tmp / "m.adrmodel"),
                          kind="distribution", author="作者己")
    vl.delete_voice("接口音", delete_weights=True)
    c = TestClient(create_app(engine=object()))
    with open(pkg, "rb") as fh:
        r = c.post("/api/adr/v1/profiles/import",
                   files={"package": ("接口音.adrmodel", fh.read())})
    assert r.status_code == 200, r.text
    assert r.json()["imported"]["locked"] is True
    body = c.get("/api/adr/v1/profiles").json()
    prof = [p for p in body["profiles"] if p["name"] == "接口音"][0]
    assert prof["locked"] is True and prof["author"] == "作者己"
    # 导出被拒 (400 + 提示锁定); 复审 #10 起导出需通过密码门, 用头的密码验证
    from adr.server import local_account
    _orig = local_account.verify_password
    local_account.verify_password = lambda p: True
    try:
        r2 = c.get("/api/adr/v1/profiles/接口音/export",
                   headers={"x-adr-password": "pw"})
    finally:
        local_account.verify_password = _orig
    assert r2.status_code == 400 and "锁定" in r2.json()["message"]
    # 回滚同样被拒
    r3 = c.post("/api/adr/v1/profiles/接口音/rollback")
    assert r3.status_code == 400
    # 删除允许
    r4 = c.delete("/api/adr/v1/profiles/接口音?weights=true")
    assert r4.status_code == 200
