"""测试 Early Stopping 机制 (M3)。"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pytest

from adr.models.sovits import SoVITS, SoVITSConfig
from adr.training.callbacks import Callback
from adr.training.dataset import VoiceCloneDataset
from adr.training.trainer import Trainer, TrainerConfig


def make_dataset(n: int = 20):
    """创建小型 dataset。"""
    from adr.data.pipeline import TrainSample
    samples = []
    for i in range(n):
        s = TrainSample(
            sample_id=f"utt_{i:03d}",
            phonemes=["zh", "ong1", "g_uan1"] * 7,  # 21 phonemes
            text="测试",
            f0=np.linspace(180, 200, 80).astype(np.float32),
            mel=np.random.randn(80, 80).astype(np.float32),
            waveform=np.random.randn(8000).astype(np.float32) * 0.1,
            sample_rate=22050,
        )
        samples.append(s)
    return VoiceCloneDataset(samples=samples)


def make_small_model():
    cfg = SoVITSConfig(
        hidden_dim=64, n_layers=2, n_heads=2, ffn_dim=128,
        vocab_size=607, content_dim=64, timbre_dim=32,
        n_mels=80, sample_rate=22050, hop_length=256,
    )
    return SoVITS(cfg)


class _EpochRecorder(Callback):
    """记录实际跑过的 epoch 数 (早停行为断言用)。"""

    def __init__(self):
        self.epochs = 0

    def on_epoch_start(self, trainer, epoch, **kwargs):
        self.epochs += 1


def _const_val(trainer, loss):
    """固定 val/loss, 让早停行为可判定 (不受随机初始化/优化噪声影响)。"""
    return {"loss": float(loss)}


def test_early_stopping_disabled_by_default(tmp_path, monkeypatch):
    """默认 early_stop_patience=0: 即使 val loss 完全不降也必须跑满全部 epoch。"""
    ds = make_dataset(4)
    model = make_small_model()
    config = TrainerConfig(
        epochs=4, batch_size=2, val_ratio=0.5,
        output_dir=str(tmp_path / "out"),
        log_every_n_steps=100, save_every_n_epochs=100,
        early_stop_patience=0,  # 关闭
    )
    trainer = Trainer(model=model, train_data=ds, config=config)
    rec = _EpochRecorder()
    trainer.callbacks.append(rec)
    # 固定不降的 val loss: 若早停误开启, 会被提前截断
    monkeypatch.setattr(trainer, "_val_epoch",
                        lambda epoch: _const_val(trainer, 1.0))
    metrics = trainer.fit()
    assert rec.epochs == 4
    assert "val/loss" in metrics
    assert trainer.epochs_no_improve == 0   # 未启用早停时不累计耐心计数


def test_early_stopping_triggers_on_plateau(tmp_path, monkeypatch):
    """早停应在 val loss 连续 patience 个 epoch 不下降时触发并截断训练。"""
    ds = make_dataset(4)
    model = make_small_model()
    config = TrainerConfig(
        epochs=20, batch_size=2, val_ratio=0.5,
        output_dir=str(tmp_path / "out"),
        log_every_n_steps=100, save_every_n_epochs=100,
        early_stop_patience=2,  # 2 epoch 不下降就停
        early_stop_min_delta=1e-3,
    )
    trainer = Trainer(model=model, train_data=ds, config=config)
    rec = _EpochRecorder()
    trainer.callbacks.append(rec)
    # 恒定 val loss: 第 1 个 epoch 记为最优, 之后连续 2 个 epoch 不降 → 第 3 轮后停
    monkeypatch.setattr(trainer, "_val_epoch",
                        lambda epoch: _const_val(trainer, 1.0))
    metrics = trainer.fit()
    assert "val/loss" in metrics
    assert rec.epochs == 3                    # 1 次改进 + patience 次不降
    assert trainer.epochs_no_improve == 2     # 触发时恰好攒满 patience
    assert trainer.best_val_loss == pytest.approx(1.0)


def test_early_stop_config_exists():
    """TrainerConfig 应有早停相关字段。"""
    cfg = TrainerConfig()
    assert hasattr(cfg, "early_stop_patience")
    assert hasattr(cfg, "early_stop_min_delta")
    assert cfg.early_stop_patience == 0
    assert cfg.early_stop_min_delta == 1e-4
