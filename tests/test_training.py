"""测试训练模块 (M1 Day 8)。

测试:
- Dataset 加载 + collate
- Optimizer / scheduler 构造
- Gradient checkpointing 开关
- Trainer 5-step smoke
- Checkpoint save/load
"""

from __future__ import annotations

import random
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from adr.data.pipeline import TrainSample


def _make_dummy_sample(idx: int) -> "TrainSample":
    """构造一个虚拟训练样本。"""
    from adr.data.pipeline import TrainSample
    np.random.seed(idx)
    return TrainSample(
        sample_id=f"dummy_{idx:04d}",
        waveform=np.random.randn(24000).astype(np.float32) * 0.1,
        sample_rate=24000,
        text=f"你好世界 第{idx}句",
        phonemes=["ni3", "hao3", "shi4", "jie4"],
        f0=np.random.uniform(80, 300, 100).astype(np.float32),
        mel=np.random.randn(80, 100).astype(np.float32) * 0.1,
        start_sec=0.0,
        end_sec=1.0,
    )


def test_dataset_construct_from_samples():
    """从内存样本构造 Dataset。"""
    from adr.training.dataset import VoiceCloneDataset

    samples = [_make_dummy_sample(i) for i in range(5)]
    ds = VoiceCloneDataset(samples=samples)
    assert len(ds) == 5
    assert len(ds.phoneme_to_id) > 4  # 至少有 4 个音素 + pad
    print(f"  Dataset: {ds}")


def test_dataset_collate():
    """测试 collate 把变长样本整理为 batch。"""
    from adr.training.dataset import VoiceCloneDataset

    samples = [_make_dummy_sample(i) for i in range(3)]
    ds = VoiceCloneDataset(samples=samples)
    batch = ds.collate([ds[0], ds[1], ds[2]])

    B = 3
    assert batch.phoneme_ids.shape[0] == B
    assert batch.phoneme_mask.shape == batch.phoneme_ids.shape
    assert batch.target_mel.dim() == 3
    assert batch.target_mel.shape[0] == B
    assert batch.target_mel.shape[1] == 80  # n_mels
    assert batch.phoneme_mask.dtype == torch.bool
    print(f"  phoneme_ids: {batch.phoneme_ids.shape}")
    print(f"  target_mel:  {batch.target_mel.shape}")
    print(f"  ref_mel:     {batch.ref_mel.shape}")


def test_dataset_split():
    """测试 train/val split。"""
    from adr.training.dataset import VoiceCloneDataset

    samples = [_make_dummy_sample(i) for i in range(10)]
    ds = VoiceCloneDataset(samples=samples)
    train_ds, val_ds = ds.split(val_ratio=0.2, seed=42)
    assert len(train_ds) + len(val_ds) == 10
    assert len(val_ds) >= 1
    # speaker_ids 与 ref 池随 split 重建
    assert len(train_ds.speaker_ids) == len(train_ds)
    assert len(train_ds._ref_pools) == len(train_ds)


def test_dataset_split_keeps_one_train_sample():
    """批次81 (#9): 样本很少时 train 至少保留 1 条, 不能全划进 val。"""
    from adr.training.dataset import VoiceCloneDataset

    samples = [_make_dummy_sample(i) for i in range(2)]
    ds = VoiceCloneDataset(samples=samples)
    train_ds, val_ds = ds.split(val_ratio=0.9, seed=0)
    assert len(train_ds) == 1
    assert len(val_ds) == 1


def test_dataset_split_single_sample_raises():
    """批次81 (#9): 只有 1 条样本时明确报错, 而不是静默训练 0 步。"""
    from adr.training.dataset import VoiceCloneDataset

    ds = VoiceCloneDataset(samples=[_make_dummy_sample(0)])
    with pytest.raises(ValueError, match="无法划分"):
        ds.split(val_ratio=0.1)


def test_dataset_ref_mel_pool_avoids_shortcut():
    """ref_mel 应取同说话人异样本, 切断 ref→target 的抄写捷径。"""
    from adr.training.dataset import VoiceCloneDataset

    samples = [_make_dummy_sample(i) for i in range(4)]
    ds = VoiceCloneDataset(samples=samples)

    # 池不含自身
    for i in range(4):
        assert i not in ds._ref_pools[i]
        assert len(ds._ref_pools[i]) == 3

    # __getitem__ 挂 _ref_mel (浅拷贝), 原样本对象不被修改
    s = ds[0]
    assert s._ref_mel is not None
    assert s._ref_mel is not samples[0].mel
    assert not hasattr(samples[0], "_ref_mel")

    # collate 后 ref_mel 不等于 target_mel (异样本)
    batch = ds.collate([ds[i] for i in range(4)])
    rT = batch.ref_mel.shape[-1]
    assert not torch.allclose(batch.ref_mel[0], batch.target_mel[0, :, :rT])


def test_dataset_multi_speaker_pools():
    """多说话人分组: 池只含同说话人的异样本。"""
    from adr.training.dataset import VoiceCloneDataset

    samples = [_make_dummy_sample(i) for i in range(4)]
    ds = VoiceCloneDataset(samples=samples, speaker_ids=["a", "a", "b", "b"])
    assert ds._ref_pools[0] == [1]
    assert ds._ref_pools[1] == [0]
    assert ds._ref_pools[2] == [3]
    assert ds._ref_pools[3] == [2]


def test_dataset_ref_mel_single_sample_fallback(caplog):
    """单样本说话人: 无异样本可用 → 回退同样本 + warning。"""
    from adr.training.dataset import VoiceCloneDataset

    samples = [_make_dummy_sample(0)]
    with caplog.at_level("WARNING", logger="adr.training.dataset"):
        ds = VoiceCloneDataset(samples=samples)
    assert ds._ref_pools[0] == []
    assert any("捷径" in r.message for r in caplog.records)

    # 回退: ref 取自身前半段
    batch = ds.collate([ds[0]])
    rT = batch.ref_mel.shape[-1]
    assert torch.allclose(batch.ref_mel[0], batch.target_mel[0, :, :rT])


def test_dataset_speaker_ids_length_mismatch():
    """speaker_ids 长度与样本数不符应报错。"""
    from adr.training.dataset import VoiceCloneDataset

    samples = [_make_dummy_sample(i) for i in range(3)]
    with pytest.raises(ValueError, match="不一致"):
        VoiceCloneDataset(samples=samples, speaker_ids=["a", "b"])


def test_dataset_from_npz_dir(tmp_path, requires_default_dict):
    """从 npz 目录加载。"""
    from adr.training.dataset import VoiceCloneDataset

    # 写 3 个虚拟 npz
    for i in range(3):
        sample = _make_dummy_sample(i)
        sample.save(tmp_path / f"sample_{i}.npz")

    ds = VoiceCloneDataset(npz_dir=tmp_path)
    assert len(ds) == 3
    # 音素会 _strip_tone 去掉声调, 'ni3' -> 'ni'
    # 用 DiffSinger PhonemeDict 时 'ni' 应在 dict 中
    assert "ni" in ds.phoneme_to_id


def test_optimizer_build():
    """测试优化器构造。"""
    from adr.training.optimizer import build_optimizer, OptimizerConfig

    model = torch.nn.Linear(10, 2)
    opt = build_optimizer(model, OptimizerConfig(lr=1e-3))
    assert opt is not None
    # 检查参数组: decay vs no_decay
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["weight_decay"] == 0.01
    assert opt.param_groups[1]["weight_decay"] == 0.0


def test_scheduler_construction():
    """测试 LR scheduler 构造。"""
    from adr.training.optimizer import build_optimizer, build_scheduler, OptimizerConfig

    model = torch.nn.Linear(10, 2)
    opt = build_optimizer(model, OptimizerConfig(lr=1e-3))
    sched = build_scheduler(opt, OptimizerConfig(warmup_steps=5, scheduler="cosine"), total_steps=100)
    assert sched is not None
    # 走一步 (先 optimizer 后 scheduler, 符合 PyTorch 约定)
    opt.step()
    sched.step()
    assert opt.param_groups[0]["lr"] > 0


def test_gradient_checkpointing():
    """测试 gradient checkpointing 开关: 包装所有 TransformerEncoderLayer。"""
    from adr.models.sovits import SoVITS, SoVITSConfig
    from adr.training.grad_ckpt import (
        enable_gradient_checkpointing,
        is_gradient_checkpointing_enabled,
    )

    model = SoVITS(SoVITSConfig(
        hidden_dim=64, n_layers=2, n_heads=4, ffn_dim=128,
        vocab_size=607, content_dim=32, timbre_dim=32,
    ))
    # decoder(2) + content_encoder(4) = 6 个 TransformerEncoderLayer
    n_layers = sum(
        1 for m in model.modules()
        if isinstance(m, torch.nn.TransformerEncoderLayer)
    )
    n = enable_gradient_checkpointing(model, enabled=True)
    assert is_gradient_checkpointing_enabled(model)
    assert n == n_layers
    # 幂等: 重复开启不重复包装
    n2 = enable_gradient_checkpointing(model, enabled=True)
    assert n2 == 0
    # 关掉
    n3 = enable_gradient_checkpointing(model, enabled=False)
    assert n3 == n_layers
    assert not is_gradient_checkpointing_enabled(model)


def _sovits_forward_backward_hook_count(model) -> int:
    """跑一次 forward+backward, 返回 decoder 第一层 linear1 的 forward 调用次数。"""
    counts = {"n": 0}
    linear1 = model.decoder.layers[0].linear1
    hook = linear1.register_forward_hook(
        lambda m, i, o: counts.__setitem__("n", counts["n"] + 1)
    )
    try:
        B, T_p, T_mel = 2, 8, 16
        batch = {
            "phoneme_ids": torch.randint(4, 100, (B, T_p)),
            "phoneme_mask": torch.ones(B, T_p, dtype=torch.bool),
            "ref_mel": torch.randn(B, 80, 8) * 0.1,
            "target_mel": torch.randn(B, 80, T_mel) * 0.1,
            "target_durations": torch.full((B, T_p), 2, dtype=torch.long),
            "f0": torch.rand(B, T_mel) * 200 + 80,
        }
        model.zero_grad(set_to_none=True)
        out = model(batch)
        out["loss"].backward()
    finally:
        hook.remove()
    return counts["n"]


def test_gradient_checkpointing_recompute():
    """证明 checkpointing 真生效: 开启后 backward 期间重计算 → linear1 forward 被调用 2 次。"""
    from adr.models.sovits import SoVITS, SoVITSConfig
    from adr.training.grad_ckpt import enable_gradient_checkpointing

    model = SoVITS(SoVITSConfig(
        hidden_dim=64, n_layers=2, n_heads=4, ffn_dim=128,
        vocab_size=607, content_dim=32, timbre_dim=32,
    ))
    model.train()

    # 关闭: 只有主 forward 1 次
    enable_gradient_checkpointing(model, enabled=False)
    assert _sovits_forward_backward_hook_count(model) == 1

    # 开启: 主 forward 1 次 + backward 重计算 1 次 = 2 次
    enable_gradient_checkpointing(model, enabled=True)
    assert _sovits_forward_backward_hook_count(model) == 2


def test_trainer_smoke():
    """Trainer 5-step smoke test。"""
    from adr.models.sovits import SoVITS, SoVITSConfig
    from adr.training import Trainer, TrainerConfig
    from adr.training.dataset import VoiceCloneDataset

    # 小模型
    model = SoVITS(SoVITSConfig(
        hidden_dim=32, n_layers=2, n_heads=2, ffn_dim=64,
        vocab_size=607, content_dim=16, timbre_dim=16,
        n_mels=80,
    ))

    # 小数据集
    samples = [_make_dummy_sample(i) for i in range(8)]
    ds = VoiceCloneDataset(samples=samples)

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = TrainerConfig(
            epochs=2,
            batch_size=2,
            use_amp=False,           # CPU 模式
            use_gradient_checkpointing=False,
            output_dir=tmp_dir,
            val_ratio=0.0,           # 不划分验证集
            warmup_steps=2,
        )
        trainer = Trainer(model=model, train_data=ds, config=config)
        metrics = trainer.fit()

        assert "train/loss" in metrics
        assert metrics["train/loss"] >= 0

        # 检查输出文件
        ckpt_dir = Path(tmp_dir) / "checkpoints"
        assert ckpt_dir.exists()
        log_file = Path(tmp_dir) / "train_log.jsonl"
        assert log_file.exists()
        print(f"  Final train loss: {metrics['train/loss']:.4f}")


def test_trainer_collate_fn_picklable():
    """批次81 (#8): num_workers>0 (Windows spawn) 需要 collate_fn 可 pickle。"""
    import pickle

    from adr.models.sovits import SoVITS, SoVITSConfig
    from adr.training import Trainer, TrainerConfig
    from adr.training.dataset import VoiceCloneDataset

    model = SoVITS(SoVITSConfig(
        hidden_dim=32, n_layers=2, n_heads=2, ffn_dim=64,
        vocab_size=607, content_dim=16, timbre_dim=16,
        n_mels=80,
    ))
    ds = VoiceCloneDataset(samples=[_make_dummy_sample(i) for i in range(4)])

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = TrainerConfig(
            epochs=1, batch_size=2, use_amp=False,
            use_gradient_checkpointing=False,
            output_dir=tmp_dir, val_ratio=0.5,
        )
        trainer = Trainer(model=model, train_data=ds, config=config)

        train_fn = pickle.loads(pickle.dumps(trainer.train_loader.collate_fn))
        assert train_fn([trainer.train_data[0]]).target_mel.shape[0] == 1

        assert trainer.val_loader is not None
        val_fn = pickle.loads(pickle.dumps(trainer.val_loader.collate_fn))
        assert val_fn([trainer.val_data[0]]).target_mel.shape[0] == 1


def test_trainer_config_num_workers_env(monkeypatch):
    """批次93: 设置中心注入 ADR_S2_NUM_WORKERS —— 未显式传参时生效。"""
    from adr.training import TrainerConfig

    monkeypatch.setenv("ADR_S2_NUM_WORKERS", "4")
    assert TrainerConfig().num_workers == 4
    # 显式传参优先
    assert TrainerConfig(num_workers=2).num_workers == 2
    # 非法/越界值忽略, 保持默认
    monkeypatch.setenv("ADR_S2_NUM_WORKERS", "abc")
    assert TrainerConfig().num_workers == 0
    monkeypatch.setenv("ADR_S2_NUM_WORKERS", "99")
    assert TrainerConfig().num_workers == 0
    monkeypatch.delenv("ADR_S2_NUM_WORKERS")
    assert TrainerConfig().num_workers == 0


def test_trainer_grad_accum_flush_at_epoch_end():
    """批次81 (#7): epoch 末尾不足一组的余数梯度补一次更新, 不再被丢弃。"""
    from adr.models.sovits import SoVITS, SoVITSConfig
    from adr.training import Trainer, TrainerConfig
    from adr.training.dataset import VoiceCloneDataset

    model = SoVITS(SoVITSConfig(
        hidden_dim=32, n_layers=2, n_heads=2, ffn_dim=64,
        vocab_size=607, content_dim=16, timbre_dim=16,
        n_mels=80,
    ))
    # 11 条 / batch 2 → drop_last 后 5 个 batch; accum 2 → 2 次边界 + 1 次 flush
    ds = VoiceCloneDataset(samples=[_make_dummy_sample(i) for i in range(11)])

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = TrainerConfig(
            epochs=1, batch_size=2, grad_accum_steps=2, use_amp=False,
            use_gradient_checkpointing=False,
            output_dir=tmp_dir, val_ratio=0.0,
        )
        trainer = Trainer(model=model, train_data=ds, config=config)
        assert len(trainer.train_loader) == 5

        trainer.fit()

        # LambdaLR.last_epoch 每次 scheduler.step() +1, 与 optimizer 有效
        # 更新次数 1:1 → ceil(5 / 2) = 3; 无 flush 时只有 2
        assert trainer.scheduler.last_epoch == 3


def test_trainer_checkpoint_save_load():
    """checkpoint 保存/加载。"""
    from adr.models.sovits import SoVITS, SoVITSConfig
    from adr.training import Trainer, TrainerConfig
    from adr.training.dataset import VoiceCloneDataset

    model = SoVITS(SoVITSConfig(
        hidden_dim=32, n_layers=2, n_heads=2, ffn_dim=64,
        vocab_size=607, content_dim=16, timbre_dim=16,
    ))
    samples = [_make_dummy_sample(i) for i in range(4)]
    ds = VoiceCloneDataset(samples=samples)

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = TrainerConfig(
            epochs=1, batch_size=2, use_amp=False,
            use_gradient_checkpointing=False,
            output_dir=tmp_dir, val_ratio=0.0,
        )
        trainer = Trainer(model=model, train_data=ds, config=config)
        # 保存
        ckpt_path = Path(tmp_dir) / "test.pt"
        trainer.save_checkpoint(ckpt_path)
        assert ckpt_path.exists()
        # 加载 (用新 trainer)
        new_model = SoVITS(SoVITSConfig(
            hidden_dim=32, n_layers=2, n_heads=2, ffn_dim=64,
            vocab_size=607, content_dim=16, timbre_dim=16,
        ))
        new_trainer = Trainer(model=new_model, train_data=ds, config=config)
        new_trainer.load_checkpoint(ckpt_path)
        print(f"  Checkpoint load OK ({ckpt_path.stat().st_size} bytes)")


def test_trainer_with_val():
    """带验证集的 trainer。"""
    from adr.models.sovits import SoVITS, SoVITSConfig
    from adr.training import Trainer, TrainerConfig
    from adr.training.dataset import VoiceCloneDataset

    model = SoVITS(SoVITSConfig(
        hidden_dim=32, n_layers=2, n_heads=2, ffn_dim=64,
        vocab_size=607, content_dim=16, timbre_dim=16,
    ))
    samples = [_make_dummy_sample(i) for i in range(10)]
    ds = VoiceCloneDataset(samples=samples)

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = TrainerConfig(
            epochs=2, batch_size=2, use_amp=False,
            use_gradient_checkpointing=False,
            output_dir=tmp_dir, val_ratio=0.2,  # 自动划分
        )
        trainer = Trainer(model=model, train_data=ds, config=config)
        assert trainer.val_loader is not None
        metrics = trainer.fit()
        assert "val/loss" in metrics
        print(f"  val/loss: {metrics['val/loss']:.4f}")


def test_callbacks_invoke():
    """测试 callback 调度。"""
    from adr.models.sovits import SoVITS, SoVITSConfig
    from adr.training import Trainer, TrainerConfig
    from adr.training.callbacks import Callback
    from adr.training.dataset import VoiceCloneDataset

    state = {"on_train_start": 0, "on_epoch_start": 0, "on_epoch_end": 0, "on_train_end": 0}

    class TrackingCallback(Callback):
        def on_train_start(self, trainer, **kw):
            state["on_train_start"] += 1
        def on_epoch_start(self, trainer, epoch, **kw):
            state["on_epoch_start"] += 1
        def on_epoch_end(self, trainer, epoch, metrics, **kw):
            state["on_epoch_end"] += 1
        def on_train_end(self, trainer, **kw):
            state["on_train_end"] += 1

    cb = TrackingCallback()
    model = SoVITS(SoVITSConfig(
        hidden_dim=32, n_layers=2, n_heads=2, ffn_dim=64,
        vocab_size=607, content_dim=16, timbre_dim=16,
    ))
    samples = [_make_dummy_sample(i) for i in range(4)]
    ds = VoiceCloneDataset(samples=samples)

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = TrainerConfig(
            epochs=3, batch_size=2, use_amp=False,
            use_gradient_checkpointing=False,
            output_dir=tmp_dir, val_ratio=0.0,
        )
        trainer = Trainer(
            model=model, train_data=ds, config=config,
            callbacks=[cb],  # 不传默认,只跟踪
        )
        trainer.fit()

    assert state["on_train_start"] == 1
    assert state["on_epoch_start"] == 3
    assert state["on_epoch_end"] == 3
    assert state["on_train_end"] == 1


def test_sovits_mel_loss_padding_mask():
    """mel loss 应按 target_mel_mask 只对有效帧计算, padding 帧不贡献损失。"""
    from adr.models.sovits import SoVITS, SoVITSConfig

    model = SoVITS(SoVITSConfig(
        hidden_dim=64, n_layers=2, n_heads=4, ffn_dim=128,
        vocab_size=607, content_dim=32, timbre_dim=32,
    ))
    model.eval()  # 固定 dropout, 保证两次 forward 可比

    B, T_p, T_mel = 2, 8, 16
    base = {
        "phoneme_ids": torch.randint(4, 100, (B, T_p)),
        "phoneme_mask": torch.ones(B, T_p, dtype=torch.bool),
        "ref_mel": torch.randn(B, 80, 8) * 0.1,
        "target_durations": torch.full((B, T_p), 2, dtype=torch.long),
        "f0": torch.rand(B, T_mel) * 200 + 80,
    }
    target = torch.randn(B, 80, T_mel) * 0.1
    mask = torch.ones(B, T_mel, dtype=torch.bool)
    mask[1, 8:] = False  # 第二个样本后半是 padding

    with torch.no_grad():
        out1 = model({**base, "target_mel": target, "target_mel_mask": mask})
        # padding 区改成极端值: 有 mask 时 loss 不应变化
        polluted = target.clone()
        polluted[1, :, 8:] = 100.0
        out2 = model({**base, "target_mel": polluted, "target_mel_mask": mask})
    assert torch.allclose(out1["loss"], out2["loss"], rtol=1e-5)

    # 对照: 无 mask 时走 F.l1_loss, 污染帧会推高 loss
    with torch.no_grad():
        out3 = model({**base, "target_mel": polluted})
    assert out3["loss"] > out2["loss"]


def test_yaml_train_section_mapping(configs_dir, caplog):
    """vram_*.yaml 的 train 嵌套键显式映射到 TrainerConfig; 未映射键 warning。"""
    import yaml
    from adr.training.trainer import TrainerConfig, apply_yaml_to_trainer_config

    with open(configs_dir / "vram_8gb.yaml", encoding="utf-8") as f:
        yaml_cfg = yaml.safe_load(f)

    cfg = TrainerConfig()
    with caplog.at_level("WARNING", logger="adr.training"):
        applied = apply_yaml_to_trainer_config(yaml_cfg, cfg)

    # 旧 hasattr 循环会静默丢弃的嵌套键, 现在正确映射
    assert cfg.batch_size == 4
    assert cfg.grad_accum_steps == 4
    assert cfg.lr == 2.0e-4
    assert cfg.epochs == 10
    assert cfg.amp_dtype == "fp16"
    assert cfg.use_gradient_checkpointing is True
    assert "gradient_accumulation_steps->grad_accum_steps" in applied

    # 未映射键汇总 warning (use_qlora 故意不映射, 由 CLI 标志控制)
    all_msgs = " ".join(r.message for r in caplog.records)
    assert "未映射" in all_msgs
    for key in ("use_flash_attn", "use_qlora", "save_every_n_steps"):
        assert key in all_msgs
    assert cfg.weight_decay == 0.01  # yaml 中无该键, 不被触碰


def test_scheduler_total_steps_divides_grad_accum():
    """total_steps 按 optimizer 更新次数计 (除以 grad_accum, 向上取整)。"""
    from adr.models.sovits import SoVITS, SoVITSConfig
    from adr.training import Trainer, TrainerConfig
    from adr.training.dataset import VoiceCloneDataset

    model = SoVITS(SoVITSConfig(
        hidden_dim=32, n_layers=2, n_heads=2, ffn_dim=64,
        vocab_size=607, content_dim=16, timbre_dim=16,
    ))
    samples = [_make_dummy_sample(i) for i in range(4)]
    ds = VoiceCloneDataset(samples=samples)

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = TrainerConfig(
            epochs=2, batch_size=2, grad_accum_steps=2,
            lr=2e-4, warmup_steps=1,
            use_amp=False, use_gradient_checkpointing=False,
            output_dir=tmp_dir, val_ratio=0.0,
        )
        trainer = Trainer(model=model, train_data=ds, config=config)
        # 4 样本 / batch 2 → 2 batches/epoch; grad_accum=2 → 1 次优化/epoch → 总 2 步
        metrics = trainer.fit()

    base_lr = 2e-4
    final_lr = metrics["train/lr"]
    # 2 个优化步 = total_steps → cosine 走完 → lr = base * min_lr_ratio (0.1)
    # 旧实现 total_steps=4 (未除以 grad_accum) 会停在 ~0.775*base
    assert abs(final_lr - base_lr * 0.1) <= 0.02 * base_lr * 0.1


def test_trainer_seed_full_and_deterministic():
    """Trainer 构造时补全 random/numpy/cuda 种子 + cudnn deterministic 开关。"""
    from adr.models.sovits import SoVITS, SoVITSConfig
    from adr.training import Trainer, TrainerConfig
    from adr.training.dataset import VoiceCloneDataset

    model = SoVITS(SoVITSConfig(
        hidden_dim=32, n_layers=2, n_heads=2, ffn_dim=64,
        vocab_size=607, content_dim=16, timbre_dim=16,
    ))
    samples = [_make_dummy_sample(i) for i in range(4)]
    ds = VoiceCloneDataset(samples=samples)

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = TrainerConfig(
            epochs=1, batch_size=2, use_amp=False,
            use_gradient_checkpointing=False,
            output_dir=tmp_dir, val_ratio=0.0,
            seed=123, deterministic=True,
        )
        trainer = Trainer(model=model, train_data=ds, config=config)

    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False

    # numpy/random 种子生效: 构造后 RNG 状态与重设 seed 后首个取值一致
    # (说明 seed 被正确设定且构造过程中无隐式消耗)
    v_np = np.random.rand()
    np.random.seed(123)
    assert v_np == np.random.rand()

    v_py = random.random()
    random.seed(123)
    assert v_py == random.random()


# ============================================================
# 断点续训: epoch/global_step 恢复 + scaler 状态 + shape 检查
# ============================================================
class _FakeScaler:
    """duck-typed GradScaler (CPU 测试用): state_dict/load_state_dict 字典语义。"""

    def __init__(self, scale: float = 65536.0):
        self._state = {"scale": scale}

    def state_dict(self):
        return dict(self._state)

    def load_state_dict(self, state):
        self._state = dict(state)


def test_trainer_resume_restores_epoch_and_global_step():
    """resume 应恢复 epoch/global_step, fit 从断点 epoch 继续而非从头。"""
    from adr.models.sovits import SoVITS, SoVITSConfig
    from adr.training import Trainer, TrainerConfig
    from adr.training.callbacks import Callback
    from adr.training.dataset import VoiceCloneDataset

    model = SoVITS(SoVITSConfig(
        hidden_dim=32, n_layers=2, n_heads=2, ffn_dim=64,
        vocab_size=607, content_dim=16, timbre_dim=16,
    ))
    samples = [_make_dummy_sample(i) for i in range(4)]
    ds = VoiceCloneDataset(samples=samples)  # batch 2 → 2 步/epoch

    seen_epochs = []

    class EpochTracker(Callback):
        def on_epoch_start(self, trainer, epoch, **kw):
            seen_epochs.append(epoch)

    def _cfg(epochs, tmp_dir):
        return TrainerConfig(
            epochs=epochs, batch_size=2, use_amp=False,
            use_gradient_checkpointing=False,
            output_dir=tmp_dir, val_ratio=0.0, warmup_steps=2,
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        # 第 1 段: 训 1 个 epoch 后存档
        trainer1 = Trainer(model=model, train_data=ds, config=_cfg(1, tmp_dir))
        trainer1.fit()
        assert trainer1.global_step == 2
        assert trainer1.current_epoch == 1
        ckpt_path = Path(tmp_dir) / "resume.pt"
        trainer1.save_checkpoint(ckpt_path)

        # 第 2 段: epochs=3, 从 epoch 1 继续 (只跑 epoch 1/2)
        model2 = SoVITS(SoVITSConfig(
            hidden_dim=32, n_layers=2, n_heads=2, ffn_dim=64,
            vocab_size=607, content_dim=16, timbre_dim=16,
        ))
        tracker = EpochTracker()
        trainer2 = Trainer(model=model2, train_data=ds, config=_cfg(3, tmp_dir),
                           callbacks=[tracker])
        trainer2.load_checkpoint(ckpt_path)
        assert trainer2._start_epoch == 1
        assert trainer2._start_global_step == 2

        trainer2.fit()
        # 修复前: 从 epoch 0 重跑 → seen_epochs == [0, 1, 2]
        assert seen_epochs == [1, 2]
        # 累计 global_step: 断点 2 + 2 epoch × 2 步 = 6 (修复前 = 4)
        assert trainer2.global_step == 6


def test_trainer_resume_old_ckpt_missing_progress_keys(caplog):
    """旧格式 ckpt (无 epoch/global_step) 应默认 0 + warning, 不报错。"""
    from adr.models.sovits import SoVITS, SoVITSConfig
    from adr.training import Trainer, TrainerConfig
    from adr.training.dataset import VoiceCloneDataset

    model = SoVITS(SoVITSConfig(
        hidden_dim=32, n_layers=2, n_heads=2, ffn_dim=64,
        vocab_size=607, content_dim=16, timbre_dim=16,
    ))
    samples = [_make_dummy_sample(i) for i in range(4)]
    ds = VoiceCloneDataset(samples=samples)

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = TrainerConfig(
            epochs=1, batch_size=2, use_amp=False,
            use_gradient_checkpointing=False,
            output_dir=tmp_dir, val_ratio=0.0,
        )
        trainer = Trainer(model=model, train_data=ds, config=config)

        # 旧格式: 只有 model_state
        ckpt_path = Path(tmp_dir) / "legacy.pt"
        torch.save({"model_state": model.state_dict()}, ckpt_path)

        with caplog.at_level("WARNING", logger="adr.training"):
            trainer.load_checkpoint(ckpt_path)

        assert trainer._start_epoch == 0
        assert trainer._start_global_step == 0
        assert any("epoch/global_step" in r.message for r in caplog.records)


def test_trainer_scaler_state_roundtrip():
    """AMP fp16 scaler 状态应写入 ckpt 并在 load 时恢复 (duck-typed scaler)。"""
    from adr.models.sovits import SoVITS, SoVITSConfig
    from adr.training import Trainer, TrainerConfig
    from adr.training.dataset import VoiceCloneDataset

    model = SoVITS(SoVITSConfig(
        hidden_dim=32, n_layers=2, n_heads=2, ffn_dim=64,
        vocab_size=607, content_dim=16, timbre_dim=16,
    ))
    samples = [_make_dummy_sample(i) for i in range(4)]
    ds = VoiceCloneDataset(samples=samples)

    def _cfg(tmp_dir):
        return TrainerConfig(
            epochs=1, batch_size=2, use_amp=False,
            use_gradient_checkpointing=False,
            output_dir=tmp_dir, val_ratio=0.0,
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        trainer1 = Trainer(model=model, train_data=ds, config=_cfg(tmp_dir))
        trainer1.scaler = _FakeScaler(scale=1234.5)  # 注入 (CPU 无 GradScaler)
        ckpt_path = Path(tmp_dir) / "scaler.pt"
        trainer1.save_checkpoint(ckpt_path)

        ckpt = torch.load(ckpt_path, weights_only=False)
        assert ckpt["scaler"]["scale"] == 1234.5

        # 恢复: 新 scaler 从 ckpt 取回 scale
        trainer2 = Trainer(model=model, train_data=ds, config=_cfg(tmp_dir))
        fake2 = _FakeScaler(scale=1.0)
        trainer2.scaler = fake2
        trainer2.load_checkpoint(ckpt_path)
        assert fake2.state_dict()["scale"] == 1234.5

        # scaler 未启用 (None) 时 ckpt 带 scaler 状态 → warning 忽略, 不崩溃
        trainer3 = Trainer(model=model, train_data=ds, config=_cfg(tmp_dir))
        assert trainer3.scaler is None
        trainer3.load_checkpoint(ckpt_path)


def test_trainer_ckpt_restores_early_stop_and_callback_state():
    """批次99 (R4-TRAIN-02): resume 恢复 best/耐心计数与 callback best。"""
    from adr.models.sovits import SoVITS, SoVITSConfig
    from adr.training import Trainer, TrainerConfig
    from adr.training.callbacks import CheckpointCallback, EarlyStoppingCallback
    from adr.training.dataset import VoiceCloneDataset

    def _mk():
        return SoVITS(SoVITSConfig(
            hidden_dim=32, n_layers=2, n_heads=2, ffn_dim=64,
            vocab_size=607, content_dim=16, timbre_dim=16,
        ))

    samples = [_make_dummy_sample(i) for i in range(4)]
    ds = VoiceCloneDataset(samples=samples)

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = TrainerConfig(
            epochs=3, batch_size=2, use_amp=False,
            use_gradient_checkpointing=False,
            output_dir=tmp_dir, val_ratio=0.0,
        )
        es1 = EarlyStoppingCallback(patience=3)
        ck1 = CheckpointCallback(tmp_dir, save_best=False)
        t1 = Trainer(model=_mk(), train_data=ds, config=config,
                     callbacks=[es1, ck1])
        t1.best_val_loss = 0.42
        t1.epochs_no_improve = 2
        es1.best_value = 0.42
        es1.counter = 2
        ck1.best_value = 0.37
        ckpt = Path(tmp_dir) / "state.pt"
        t1.save_checkpoint(ckpt)

        es2 = EarlyStoppingCallback(patience=3)
        ck2 = CheckpointCallback(tmp_dir, save_best=False)
        t2 = Trainer(model=_mk(), train_data=ds, config=config,
                     callbacks=[es2, ck2])
        t2.load_checkpoint(ckpt)

        assert t2.best_val_loss == pytest.approx(0.42)
        assert t2.epochs_no_improve == 2
        assert es2.best_value == pytest.approx(0.42)
        assert es2.counter == 2
        assert es2.should_stop is False   # resume 不应立刻停
        assert ck2.best_value == pytest.approx(0.37)


def test_trainer_ckpt_shape_mismatch_raises():
    """非 LoRA: 键存在但 shape 不一致应 raise (含 key/期望/实际 shape)。"""
    from adr.models.sovits import SoVITS, SoVITSConfig
    from adr.training import Trainer, TrainerConfig
    from adr.training.dataset import VoiceCloneDataset

    model = SoVITS(SoVITSConfig(
        hidden_dim=32, n_layers=2, n_heads=2, ffn_dim=64,
        vocab_size=607, content_dim=16, timbre_dim=16,
    ))
    samples = [_make_dummy_sample(i) for i in range(4)]
    ds = VoiceCloneDataset(samples=samples)

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = TrainerConfig(
            epochs=1, batch_size=2, use_amp=False,
            use_gradient_checkpointing=False,
            output_dir=tmp_dir, val_ratio=0.0,
        )
        trainer = Trainer(model=model, train_data=ds, config=config)

        # 构造 shape 不一致的 ckpt: 切掉一个权重的首行
        full = model.state_dict()
        key = next(k for k, v in full.items() if v.dim() >= 2 and v.shape[0] > 1)
        bad = {k: v.clone() for k, v in full.items()}
        bad[key] = bad[key][1:]
        ckpt_path = Path(tmp_dir) / "bad_shape.pt"
        torch.save({"model_state": bad, "use_lora": False}, ckpt_path)

        with pytest.raises(RuntimeError, match="shape mismatch"):
            trainer.load_checkpoint(ckpt_path)


def test_trainer_ckpt_missing_keys_tolerated(caplog):
    """非 LoRA: ckpt 缺部分键 (旧基座缺新模块) 保持容错语义, 不 raise。"""
    from adr.models.sovits import SoVITS, SoVITSConfig
    from adr.training import Trainer, TrainerConfig
    from adr.training.dataset import VoiceCloneDataset

    model = SoVITS(SoVITSConfig(
        hidden_dim=32, n_layers=2, n_heads=2, ffn_dim=64,
        vocab_size=607, content_dim=16, timbre_dim=16,
    ))
    samples = [_make_dummy_sample(i) for i in range(4)]
    ds = VoiceCloneDataset(samples=samples)

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = TrainerConfig(
            epochs=1, batch_size=2, use_amp=False,
            use_gradient_checkpointing=False,
            output_dir=tmp_dir, val_ratio=0.0,
        )
        trainer = Trainer(model=model, train_data=ds, config=config)

        # 删掉一个键模拟旧基座 ckpt 缺新增模块
        full = model.state_dict()
        drop_key = sorted(full.keys())[-1]
        partial = {k: v for k, v in full.items() if k != drop_key}
        ckpt_path = Path(tmp_dir) / "partial.pt"
        torch.save({"model_state": partial, "use_lora": False}, ckpt_path)

        with caplog.at_level("INFO", logger="adr.training"):
            trainer.load_checkpoint(ckpt_path)  # 不应 raise

        assert any("new params (random init)" in r.message for r in caplog.records)


@pytest.mark.parametrize("name", ["cosine", "warmup_cosine"])
def test_scheduler_cosine_clamps_after_total(name):
    """step 超过 total_steps 后 progress 应 clamp 到 1, LR 停在 min_lr_ratio 不回升。"""
    from adr.training.optimizer import OptimizerConfig, build_scheduler

    model = torch.nn.Linear(4, 4)
    base_lr = 1e-3
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr)
    sched = build_scheduler(
        opt,
        OptimizerConfig(lr=base_lr, warmup_steps=2, scheduler=name),
        total_steps=10,
    )

    lrs = []
    for _ in range(30):
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])

    # 走完后停在 min_lr_ratio*base (1e-4); 旧实现 cos 越界回升到 ~5.5e-4
    assert lrs[-1] == pytest.approx(base_lr * 0.1, rel=1e-6)
    assert max(lrs[10:]) <= base_lr * 0.1 + 1e-12
