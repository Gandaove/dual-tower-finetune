"""双塔零样本图像分类与跨模态检索离线验证

根据检查点所在目录自动加载模型与数据配置快照，支持动态覆盖路径、
多级批大小推断、LoRA 权重状态自适应校验以及混淆矩阵和指标导出。
"""
from __future__ import annotations

import argparse
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from dataset.dataset import build_dual_tower_datamodule
from models.dual_tower_multimodal import build_model as build_dual_tower_model
from utils.config import (
    Config,
    TrainConfig,
    assert_no_peft_model,
    load_checkpoint_configs,
    resolve_device,
    verify_merged_checkpoint,
)
from utils.evaluator import Evaluator
from utils.logger import get_logger

_log = get_logger("valid")


class StandaloneValidator:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.ckpt_path = Path(args.ckpt_path).resolve()
        if not self.ckpt_path.is_file():
            raise FileNotFoundError(f"未找到指定的权重检查点文件: {self.ckpt_path}")

        self.ckpt_dir = self.ckpt_path.parent
        self.output_dir = Path(args.output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = resolve_device(args.devices)

        # 拦截未合并的 LoRA 检查点
        verify_merged_checkpoint(self.ckpt_path)
        self.model_cfg, self.data_cfg = load_checkpoint_configs(self.ckpt_path, args.data_config)
        self.model_cfg.use_lora = False

        self.batch_size = (
            args.batch_size
            if (args.batch_size and args.batch_size > 0)
            else (self.model_cfg.eval.batch_size or 32)
        )
        self.train_cfg = TrainConfig(
            output_dir=str(self.output_dir),
            batch_size=self.batch_size,
            num_workers=args.num_workers,
            devices=args.devices,
            freeze_mode="both",
        )
        self.model_cfg.use_lora = False

    def run(self) -> Dict[str, float]:
        dm = build_dual_tower_datamodule(self.data_cfg, self.train_cfg)
        dm.setup("validate")

        cfg = Config(model=self.model_cfg, data=self.data_cfg, train=self.train_cfg)
        model = build_dual_tower_model(cfg, classes=dm.taxonomy.cnames, transform=dm.transform)

        # 防御性断言：确保无任何 LoRA/PEFT 包装类漏网
        assert_no_peft_model(model)

        _log.info(f"[Run] 读取检查点权重: {self.ckpt_path.name}")
        model.load_safetensors(str(self.ckpt_path), load_opt=False)
        model = model.to(self.device)
        model.eval()

        _log.info(f"[Run] 启动 Evaluator 评估流程 (Batch Size: {self.batch_size})...")
        evaluator = Evaluator(
            model=model,
            model_cfg=self.model_cfg,
            taxonomy=dm.taxonomy,
            device=self.device,
        )

        metrics, proto = evaluator.evaluate(
            dataloader=dm.val_dataloader(),
            desc=f"[Validating: {self.ckpt_path.stem}]",
        )

        if self.args.save_confusion_matrix and evaluator.last_confusion is not None:
            # 提取全量预测与真值数组 (需在 evaluator.evaluate 循环中将 y_true_list/y_pred_list 赋给实例变量)
            y_true = np.array(evaluator.y_true, dtype=np.int32)
            y_pred = np.array(evaluator.y_pred, dtype=np.int32)

            if proto is None and getattr(model, "metric_head", None) is not None:
                proto = F.normalize(
                    F.normalize(model.metric_head.sub_centers.detach().float(), dim=-1).mean(dim=1),
                    dim=-1,
                )

            if proto is not None:
                json_out = self.output_dir / "confusion_intensity.json"
                png_out = self.output_dir / "full_confusion_matrix.png"

                evaluator.export_full_confusion_artifacts(
                    y_true=y_true,
                    y_pred=y_pred,
                    proto=proto,
                    out_json_path=json_out,
                    out_png_path=png_out,
                    alpha=0.7,
                )
            else:
                _log.warning("[Export] proto 为空且无 metric_head，跳过全量混淆强度矩阵导出")

        _log.info("==================== 验证指标结果 ====================")
        for k, v in metrics.items():
            _log.info(f"{k:25s}: {v:.4f}" if isinstance(v, float) else f"{k:25s}: {v}")
        _log.info("=====================================================")

        metrics_file = self.output_dir / "valid_metrics.json"
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        _log.info(f"[Export] 评估指标已保存: {metrics_file}")

        if evaluator.last_confusion is not None:
            cm_path = self.output_dir / "confusion_matrix.png"
            Evaluator.save_confusion_png(
                evaluator.last_confusion, 
                str(cm_path),
                best_f1=metrics.get(self.model_cfg.eval.save_metric, metrics.get("zeroshot_f1", None))
            )
            _log.info(f"[Export] 混淆矩阵已保存")

        return metrics


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Dual-Tower Standalone Validation Engine")
    p.add_argument("--ckpt_path", required=True, help="已合并的全量 safetensors 权重路径")
    p.add_argument("--data_config", default=None, help="覆盖用的外部 data.yaml 路径 (缺省读取检查点同级快照)")
    p.add_argument("--output_dir", default="./outputs/valid", help="指标及混淆矩阵输出目录")
    p.add_argument("--batch_size", type=int, default=None, help="批大小 (缺省回退快照 eval.batch_size，再回退 32)")
    p.add_argument("--num_workers", type=int, default=8, help="DataLoader 进程数")
    p.add_argument("--devices", default="auto", help="计算设备: 'auto', '0', '1', '-1'(cpu)")
    p.add_argument("--save_confusion_matrix", action="store_true", help="是否计算并导出全量混淆强度 JSON 与热力图")
    return p


def main(argv: Optional[List[str]] = None):
    args = build_parser().parse_args(argv)
    validator = StandaloneValidator(args)
    validator.run()


if __name__ == "__main__":
    main()
