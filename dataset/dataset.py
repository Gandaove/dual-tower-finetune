from __future__ import annotations

import io
import itertools
import json
import os
import random
from pathlib import Path
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple, Union, Iterator

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, Sampler

from dataset.augment import DualTowerTransforms
from utils.config import DataConfig, SamplerConfig, TrainConfig, TaxonomyClasses
from utils.logger import get_logger

_log = get_logger("data")


def load_manifest(path: Union[str, Path]) -> Dict[str, List[str]]:
    """读取包含多条 Caption 的 Manifest JSON 文件。
    
    格式: {"{alias}+{image_name}": ["caption1", "caption2"]}
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Manifest 未找到: {p}")
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = {}
    for k, v in data.items():
        if isinstance(v, list):
            records[k] = v
        elif isinstance(v, dict):
            records[k] = v.get("captions", [])
        else:
            records[k] = [str(v)]
    return records


class LazyLMDBReader:
    """跨进程安全的单文件 LMDB 懒加载读取器 (subdir=False)"""

    def __init__(self, lmdb_path: Optional[str]):
        self.lmdb_path = lmdb_path
        self._env = None
        self._txn = None
        self._pid: Optional[int] = None
        self._is_valid = bool(lmdb_path and Path(lmdb_path).is_file())

    def _init_db(self):
        if not self._is_valid:
            return
        cur_pid = os.getpid()
        if self._env is not None and self._pid == cur_pid:
            return

        self._pid = cur_pid
        try:
            import lmdb
            self._env = lmdb.open(
                self.lmdb_path,
                subdir=False,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
            )
            self._txn = self._env.begin(write=False)
        except Exception as e:
            _log.warning(f"[LMDB] 打开失败, 退化为普通磁盘寻址: {e}")
            self._is_valid = False
            self._env = None
            self._txn = None

    def read(self, key: str) -> Optional[bytes]:
        if not self._is_valid:
            return None
        self._init_db()
        if self._txn is None:
            return None
        return self._txn.get(key.encode("utf-8"))

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None
            self._txn = None

    def __del__(self):
        self.close()


class ImageIOHandler:
    @staticmethod
    def decode(raw_bytes: bytes) -> np.ndarray:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        cv_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if cv_img is not None:
            return cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            return np.array(pil_img.convert("RGB"))


class HardNegativeBatchSampler(Sampler[List[int]]):
    """均衡多样性与混淆矩阵联合引导的批次采样器。

    - class_balance (β in [0, 1]): 0=自然分布, 越大越均衡且越排斥 batch 内同类重复, 1=完全均衡且严格无同类。
    - confusion_json + hard_prob: 以一定概率依据混淆强度挑选与锚点最易混淆的竞争物种。
    - 类内使用洗牌队列并跨 epoch 延续，降低同一类下重复采样的频次；DDP 下共享种子并按 rank 切片避免撞车。
    """

    def __init__(
        self,
        dataset_items: List[Tuple[str, List[str]]],
        batch_size: int,
        class_balance: float = 0.0,
        confusion_json: Optional[str | Path] = None,
        hard_prob: float = 0.0,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        log_info: bool = True,
    ):
        self.batch_size = batch_size
        self.class_balance = max(0.0, min(1.0, float(class_balance)))
        self.hard_prob = max(0.0, min(1.0, float(hard_prob)))
        self.rank = rank
        self.world_size = max(1, world_size)
        # 所有 rank 使用相同随机种子与类别序，保证全局 batch 划分同步且互补
        self.rng = random.Random(seed)

        self.alias_to_indices: Dict[str, List[int]] = defaultdict(list)
        for idx, (key, _) in enumerate(dataset_items):
            raw_alias = key.split("+", 1)[0] if "+" in key else Path(key).parent.name
            self.alias_to_indices[raw_alias.strip().lower()].append(idx)

        self.all_aliases = sorted(self.alias_to_indices.keys())
        self.class_weights = [
            float(len(self.alias_to_indices[a])) ** (1.0 - self.class_balance) for a in self.all_aliases
        ]
        self.class_cum_weights = list(itertools.accumulate(self.class_weights))
        self._queues: Dict[str, List[int]] = {}

        self.confusion_distributions: Dict[str, Tuple[List[str], List[float]]] = {}
        if confusion_json:
            self._load_confusion_json(Path(confusion_json), log_info=log_info)
        elif log_info:
            _log.info(
                f"[Sampler] 启用均衡多样性采样器 (无混淆矩阵) | "
                f"classes={len(self.all_aliases)} | class_balance={self.class_balance:.2f}"
            )

        total_batches = max(1, len(dataset_items) // self.batch_size)
        self.num_batches = max(1, total_batches // self.world_size)

    def _load_confusion_json(self, json_path: Path, log_info: bool = True):
        if not json_path.is_file():
            if log_info:
                _log.warning(f"[Sampler] 未找到混淆矩阵文件: {json_path}，已跳过难负例采样")
            return
        with open(json_path, "r", encoding="utf-8") as f:
            raw_data: Dict[str, Dict[str, float]] = json.load(f)

        for src, targets in raw_data.items():
            src_clean = src.strip().lower()
            if src_clean not in self.alias_to_indices:
                continue

            cands, weights = [], []
            for dst, score in targets.items():
                dst_clean = dst.strip().lower()
                w = float(score)
                if w > 0.0 and dst_clean in self.alias_to_indices and dst_clean != src_clean:
                    cands.append(dst_clean)
                    weights.append(w)

            if cands:
                self.confusion_distributions[src_clean] = (cands, weights)

        if log_info:
            matched = len(self.confusion_distributions)
            total = len(self.all_aliases)
            ratio = matched / max(1, total)
            _log.info(
                f"[Sampler] 混淆矩阵加载完成: 匹配 {matched}/{total} 类 ({ratio:.1%}) | "
                f"class_balance={self.class_balance:.2f} | hard_prob={self.hard_prob:.2f}"
            )
            if matched == 0 or ratio < 0.2:
                _log.warning(
                    f"[Sampler] 混淆矩阵类覆盖率过低 ({matched}/{total}, {ratio:.1%})，请检查 alias 命名是否与数据集一致"
                )

    def _weighted_sample_no_replace(self, pop: List[str], weights: List[float], k: int) -> List[str]:
        p, w = list(pop), list(weights)
        res = []
        for _ in range(k):
            chosen = self.rng.choices(p, weights=w, k=1)[0]
            idx = p.index(chosen)
            res.append(chosen)
            p.pop(idx)
            w.pop(idx)
        return res

    def _pop_sample(self, alias: str) -> int:
        q = self._queues.get(alias)
        if not q:
            q = list(self.alias_to_indices[alias])
            self.rng.shuffle(q)
            self._queues[alias] = q
        return q.pop()

    def _make_batch(self) -> List[int]:
        anchor = self.rng.choices(self.all_aliases, cum_weights=self.class_cum_weights, k=1)[0]
        selected = [anchor]
        selected_set = {anchor}

        if (
            self.confusion_distributions
            and self.hard_prob > 0.0
            and self.rng.random() < self.hard_prob
            and anchor in self.confusion_distributions
        ):
            cands, weights = self.confusion_distributions[anchor]
            k = min(len(cands), self.batch_size - 1)
            if k > 0:
                chosen_hards = self._weighted_sample_no_replace(cands, weights, k)
                selected.extend(chosen_hards)
                selected_set.update(chosen_hards)

        num_total_classes = len(self.all_aliases)
        while len(selected) < self.batch_size:
            picked = None
            for _ in range(32):
                cand = self.rng.choices(self.all_aliases, cum_weights=self.class_cum_weights, k=1)[0]
                if (
                    cand not in selected_set
                    or len(selected_set) >= num_total_classes
                    or self.rng.random() >= self.class_balance
                ):
                    picked = cand
                    break
            if picked is None:
                rem_pairs = [(a, w) for a, w in zip(self.all_aliases, self.class_weights) if a not in selected_set]
                if rem_pairs:
                    rem_aliases, rem_weights = zip(*rem_pairs)
                    picked = self.rng.choices(rem_aliases, weights=rem_weights, k=1)[0]
                else:
                    picked = self.rng.choices(self.all_aliases, cum_weights=self.class_cum_weights, k=1)[0]
            selected.append(picked)
            selected_set.add(picked)

        batch_indices = [self._pop_sample(alias) for alias in selected]
        self.rng.shuffle(batch_indices)
        return batch_indices

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        global_batches = self.num_batches * self.world_size
        for i in range(global_batches):
            batch = self._make_batch()
            if i % self.world_size == self.rank:
                yield batch


class DualTowerDataset(Dataset):
    def __init__(
        self,
        manifest: Dict[str, List[str]],
        root: Union[str, Path],
        transform: Callable[[np.ndarray, bool], torch.Tensor],
        is_train: bool = False,
        images_path: Optional[str] = None,
        caption_sample_mode: str = "random",
        consistency_ratio: float = 0.0,
    ):
        self.items: List[Tuple[str, List[str]]] = list(manifest.items())
        self.root = Path(root)
        self.transform = transform
        self.is_train = is_train
        self.caption_sample_mode = caption_sample_mode
        self.consistency_ratio = max(0.0, min(1.0, float(consistency_ratio)))
        assert self.caption_sample_mode in ('random', 'first', 'concat'), f"Unsupport caption sample mode: {self.caption_sample_mode}"
        self._aug_enabled = torch.tensor([1 if is_train else 0], dtype=torch.uint8).share_memory_()

        # 判断读取存储介质
        self.use_lmdb = bool(images_path and images_path.lower().endswith(".lmdb"))
        self.lmdb = LazyLMDBReader(images_path) if self.use_lmdb else None
        self.raw_images_dir = Path(images_path) if (images_path and not self.use_lmdb) else self.root
        self.io = ImageIOHandler()

    @property
    def aug_enabled(self) -> bool:
        return bool(self._aug_enabled[0].item())

    @aug_enabled.setter
    def aug_enabled(self, value: bool):
        self._aug_enabled[0] = 1 if value else 0

    def _read_bytes(self, key: str) -> bytes:
        if self.lmdb is not None:
            raw = self.lmdb.read(key)
            if raw is not None:
                return raw

        if "+" in key:
            cname, img_name = key.split("+", 1)
            candidates = [
                self.raw_images_dir / cname / img_name,
                self.root / cname / img_name,
            ]
        else:
            candidates = [
                self.raw_images_dir / key,
                self.root / key,
            ]

        for file_path in candidates:
            if file_path.is_file():
                return file_path.read_bytes()

        raise FileNotFoundError(f"未找到图像文件: {key}")

    def _sample_caption(self, captions: List[str]) -> str:
        if not captions:
            return ""
        if self.caption_sample_mode == "first":
            return captions[0]
        elif self.caption_sample_mode == "concat":
            return "; ".join(captions)
        elif self.caption_sample_mode == "random":
            return random.choice(captions)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        key, captions = self.items[idx]

        raw_bytes = self._read_bytes(key)
        img_rgb = self.io.decode(raw_bytes)

        use_aug = self.is_train and self.aug_enabled
        if use_aug and self.consistency_ratio > 0.0 and random.random() < self.consistency_ratio:
            pixel_tensor, deg_tensor = self.transform.apply_pair(img_rgb)
            has_deg = True
        else:
            pixel_tensor = self.transform(img_rgb, train=use_aug)
            deg_tensor = None
            has_deg = False

        caption = self._sample_caption(captions)
        # 从规范 Key "{alias}+{image_name}" 中剥离中文全拼名作为分类 Ground Truth
        label = key.split("+", 1)[0] if "+" in key else Path(key).parent.name

        return {
            "image": pixel_tensor,
            "image_deg": deg_tensor,
            "has_deg": has_deg,
            "text": caption,
            "label": label,
            "path": key,
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "text": [b["text"] for b in batch],
        "label": [b["label"] for b in batch],
        "path": [b["path"] for b in batch],
    }
    deg_indices = [i for i, b in enumerate(batch) if b.get("has_deg")]
    if deg_indices:
        out["deg_indices"] = torch.tensor(deg_indices, dtype=torch.long)
        out["image_deg"] = torch.stack([batch[i]["image_deg"] for i in deg_indices], dim=0)
    return out


class DualTowerDataModule(LightningDataModule):
    def __init__(
        self,
        data_cfg: DataConfig,
        train_cfg: TrainConfig,
    ):
        super().__init__()
        self.cfg = data_cfg
        self.train_cfg = train_cfg
        self.consistency_ratio = max(0.0, min(1.0, float(data_cfg.consistency_ratio)))
        self.root = Path(data_cfg.root)
        self.transform = DualTowerTransforms(data_cfg)

        self.taxonomy: Optional[TaxonomyClasses] = None
        self.classes: List[str] = []

        self._train_ds: Optional[DualTowerDataset] = None
        self._val_ds: Optional[DualTowerDataset] = None
        self._resolved_images_path: Optional[str] = None
        self._sampler_logged: bool = False

    @property
    def cname_classes(self) -> List[str]:
        return self.taxonomy.cnames if self.taxonomy else []

    @property
    def latin_classes(self) -> List[str]:
        return self.taxonomy.latins if self.taxonomy else []

    def _resolve_images_path(self) -> Optional[str]:
        if not self.cfg.images:
            return None
        cand = Path(self.cfg.images)
        if cand.is_absolute() and cand.exists():
            return str(cand)
        cand_root = self.root / self.cfg.images
        return str(cand_root)

    def setup(self, stage: Optional[str] = None):
        self._resolved_images_path = self._resolve_images_path()

        # 解析物种类别映射
        csv_path = Path(self.cfg.class_map_csv)
        if not csv_path.is_absolute():
            csv_path = self.root / csv_path
        self.taxonomy = TaxonomyClasses.from_csv(csv_path, anchors_yaml=self.cfg.anchors_yaml)
        self.classes = self.taxonomy.cnames

        # 路由挂载数据集
        is_fit = stage in (None, "fit")
        is_eval = stage in (None, "fit", "validate", "test")

        if is_fit:
            train_manifest = load_manifest(self.root / self.cfg.train)
            self._train_ds = DualTowerDataset(
                manifest=train_manifest,
                root=self.root,
                transform=self.transform,
                is_train=True,
                images_path=self._resolved_images_path,
                caption_sample_mode=self.cfg.caption_sample,
                consistency_ratio=self.consistency_ratio,
            )

        if is_eval:
            val_manifest = load_manifest(self.root / self.cfg.val)
            self._val_ds = DualTowerDataset(
                manifest=val_manifest,
                root=self.root,
                transform=self.transform,
                is_train=False,
                images_path=self._resolved_images_path,
                caption_sample_mode=self.cfg.val_caption_sample,
            )

        train_len = len(self._train_ds) if self._train_ds else 0
        val_len = len(self._val_ds) if self._val_ds else 0
        _log.info(
            f"[DataModule] 类别基准总数={len(self.taxonomy.pos_latins)} | "
            f"train_samples={train_len} | val_samples={val_len} | "
            f"images_mode={'LMDB' if (self._resolved_images_path and self._resolved_images_path.endswith('.lmdb')) else 'Filesystem'}"
        )

    def set_augment_status(self, enabled: bool):
        if self._train_ds is not None:
            self._train_ds.aug_enabled = enabled

    def _resolve_confusion_path(self, warn: bool = False) -> Optional[Path]:
        sampler_cfg = self.cfg.sampler or SamplerConfig()
        confusion_json = getattr(sampler_cfg, "confusion_json", None)
        if not confusion_json:
            return None
        cand = Path(confusion_json)
        if cand.is_file():
            return cand
        if not cand.is_absolute():
            root_cand = self.root / cand
            if root_cand.is_file():
                return root_cand
        if warn:
            _log.warning(f"[Sampler] 未找到混淆矩阵文件: {confusion_json}，已跳过难负例采样")
        return None

    def train_dataloader(self) -> DataLoader:
        if self._train_ds is None:
            raise RuntimeError("Train dataset 未初始化，请先调用 setup('fit')")

        is_dist = torch.distributed.is_available() and torch.distributed.is_initialized()
        rank = torch.distributed.get_rank() if is_dist else 0
        world_size = torch.distributed.get_world_size() if is_dist else 1

        sampler_cfg = self.cfg.sampler or SamplerConfig()
        class_balance = max(0.0, min(1.0, float(sampler_cfg.class_balance)))
        hard_prob = max(0.0, min(1.0, float(sampler_cfg.hard_prob)))
        should_log = (rank == 0 and not self._sampler_logged)
        confusion_path = self._resolve_confusion_path(warn=should_log)

        if class_balance > 0.0 or (confusion_path is not None and hard_prob > 0.0):
            batch_sampler = HardNegativeBatchSampler(
                dataset_items=self._train_ds.items,
                batch_size=self.train_cfg.batch_size,
                class_balance=class_balance,
                confusion_json=confusion_path,
                hard_prob=hard_prob,
                seed=self.train_cfg.seed,
                rank=rank,
                world_size=world_size,
                log_info=should_log,
            )
            self._sampler_logged = True
            return DataLoader(
                self._train_ds,
                batch_sampler=batch_sampler,
                num_workers=self.train_cfg.num_workers,
                collate_fn=collate_fn,
                pin_memory=torch.cuda.is_available(),
                persistent_workers=self.train_cfg.num_workers > 0,
            )

        self._sampler_logged = True

        if world_size > 1:
            from torch.utils.data.distributed import DistributedSampler
            sampler = DistributedSampler(
                self._train_ds,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=self.train_cfg.seed,
                drop_last=True,
            )
            return DataLoader(
                self._train_ds,
                batch_size=self.train_cfg.batch_size,
                sampler=sampler,
                num_workers=self.train_cfg.num_workers,
                collate_fn=collate_fn,
                drop_last=True,
                pin_memory=torch.cuda.is_available(),
                persistent_workers=self.train_cfg.num_workers > 0,
            )

        return DataLoader(
            self._train_ds,
            batch_size=self.train_cfg.batch_size,
            shuffle=True,
            num_workers=self.train_cfg.num_workers,
            collate_fn=collate_fn,
            drop_last=True,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.train_cfg.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        if self._val_ds is None:
            raise RuntimeError("Val dataset 未初始化，请先调用 setup('validate')")
        return DataLoader(
            self._val_ds,
            batch_size=self.train_cfg.batch_size,
            shuffle=False,
            num_workers=self.train_cfg.num_workers,
            collate_fn=collate_fn,
            drop_last=False,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.train_cfg.num_workers > 0,
        )


def build_dual_tower_datamodule(data_cfg: DataConfig, train_cfg: TrainConfig):
    return DualTowerDataModule(data_cfg, train_cfg)
