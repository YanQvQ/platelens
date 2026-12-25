# ============================================
# PlateLens 车牌识别系统 - 命令行工具：预处理、训练与评估
# @Author : YanQvQ
# @GitHub : https://github.com/YanQvQ
# @Time   : 2026-11-05
# @File   : scripts/cli.py
# ============================================

"""PlateLens 命令行工具：预处理、训练与评估。

子命令
------
    python scripts/cli.py prepare             # 解压并整理成检测 / 识别数据集
    python scripts/cli.py detect --epochs 15  # 训练 YOLOv8 车牌检测
    python scripts/cli.py rec --epochs 30     # 训练 CRNN 字符识别
    python scripts/cli.py evaluate --num 500  # 在验证集上评估端到端效果
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from platelens import config  # noqa: E402
from platelens.data import (PLATE_CHARS, PROVINCES, PlateAnnotation,  # noqa: E402
                            load_yolo_annotations)
from platelens.utils import imread, imwrite  # noqa: E402


# ────────────────────────────── 预处理 ──────────────────────────────
def link_or_copy(src: str, dst: Path) -> None:
    """优先硬链接（零额外磁盘占用），失败时退回复制。"""
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def crop_plate(image, annotation: PlateAnnotation, pad_ratio: float = 0.06):
    """按外接框裁剪车牌，四周留一点边距；太小则返回 None。"""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = annotation.bbox
    pad_x = int((x2 - x1) * pad_ratio)
    pad_y = int((y2 - y1) * pad_ratio)
    x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    x2, y2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
    if x2 - x1 < 8 or y2 - y1 < 4:
        return None
    return image[y1:y2, x1:x2]


def _load_split(images_dir: Path, labels_dir: Path) -> list[PlateAnnotation]:
    return load_yolo_annotations(str(images_dir), str(labels_dir))


def _province(text: str) -> str:
    return text[0] if text else ""


def _province_dist(annotations: list[PlateAnnotation]) -> Counter:
    return Counter(_province(a.text) for a in annotations if a.text)


def _balance_provinces(annotations: list[PlateAnnotation], cap: int, minimum: int,
                        rng: random.Random) -> tuple[list[PlateAnnotation], int]:
    """按省份配额重采样：大省下采样到 cap，小省重复采样到 minimum。

    小省的重复样本只是一行 TSV，训练时每次都会走随机增强，等价于过采样。
    """
    groups: dict[str, list[PlateAnnotation]] = {}
    for annotation in annotations:
        if annotation.text:
            groups.setdefault(annotation.text[0], []).append(annotation)

    result = [annotation for annotation in annotations if not annotation.text]
    duplicated = 0
    for province, items in sorted(groups.items()):
        chosen = items
        if cap and len(items) > cap:
            chosen = rng.sample(items, cap)
        elif minimum and len(chosen) < minimum:
            extra = minimum - len(chosen)
            chosen = chosen + [rng.choice(chosen) for _ in range(extra)]
            duplicated += extra
        result.extend(chosen)
    return result, duplicated


def prepare(raw_dirs: list[str] | None = None, limit: int = 0, val_ratio: float = 0.08,
            seed: int = 42, province_cap: int = 0, province_min: int = 0) -> dict:
    """把 YOLO 数据集整理成检测 / 识别训练集。

    输入 ``images`` + ``labels``（标签每行 ``class cx cy w h [车牌号]``）；
    可传多个目录合并，例如同时使用本省数据与外部多省数据。
    已划分 ``images/{train,val}`` 的目录沿用其划分，其余按 ``val_ratio`` 随机划分。

    ``province_cap`` 限制单省最多样本数（下采样），``province_min`` 保证
    单省至少样本数（重复采样），用来缓解「皖牌占 90% 以上」这类偏斜。
    """
    import cv2

    roots = [Path(path) for path in (raw_dirs or [])] or [config.RAW_DIR]
    train_annotations: list[PlateAnnotation] = []
    val_annotations: list[PlateAnnotation] = []
    pool: list[PlateAnnotation] = []

    for root in roots:
        if (root / "images" / "train").is_dir() and (root / "images" / "val").is_dir():
            train_annotations += _load_split(root / "images" / "train", root / "labels" / "train")
            val_annotations += _load_split(root / "images" / "val", root / "labels" / "val")
            print(f"[读取] {root} 沿用已有划分")
        else:
            pool += _load_split(root / "images", root / "labels")
            print(f"[读取] {root} 平铺数据 {len(pool)} 条标注")

    if not train_annotations and not val_annotations and not pool:
        raise RuntimeError(
            "没有可用的 YOLO 标注\n"
            "请准备 images/ 与 labels/，标签每行：class cx cy w h 车牌号"
        )

    if pool:
        rng = random.Random(seed)
        rng.shuffle(pool)
        n_val = max(1, int(len(pool) * val_ratio))
        val_annotations += pool[:n_val]
        train_annotations += pool[n_val:]

    if limit:
        train_annotations = train_annotations[:limit]
        val_annotations = val_annotations[:limit]

    duplicated = 0
    if province_cap or province_min:
        train_annotations, duplicated = _balance_provinces(
            train_annotations, province_cap, province_min, random.Random(seed)
        )

    print(f"[划分] train={len(train_annotations)} val={len(val_annotations)}"
          + (f"（省份重采样 +{duplicated}）" if duplicated else ""))

    for split in ("train", "val"):
        for directory in (
            config.DETECT_DIR / "images" / split,
            config.DETECT_DIR / "labels" / split,
            config.REC_DIR / "images" / split,
            config.REC_DIR / "labels",
        ):
            directory.mkdir(parents=True, exist_ok=True)

    used_names: set[str] = set()
    texts: dict[str, list[tuple[str, str]]] = {"train": [], "val": []}
    stats = {"train": 0, "val": 0, "skipped": 0}
    val_items: list[dict] = []

    for split, items in (("train", train_annotations), ("val", val_annotations)):
        # 同一张图的重采样副本只生成一次图片 / 标签 / 裁剪图
        unique: dict[tuple[str, tuple[int, int, int, int]], PlateAnnotation] = {}
        for annotation in items:
            unique.setdefault((annotation.path, annotation.bbox), annotation)

        grouped: dict[str, list[PlateAnnotation]] = {}
        for annotation in unique.values():
            grouped.setdefault(annotation.path, []).append(annotation)

        crop_map: dict[tuple[str, tuple[int, int, int, int]], str] = {}

        for index, (path, annotations) in enumerate(grouped.items()):
            image = imread(path)
            if image is None:
                stats["skipped"] += len(annotations)
                continue

            base = os.path.splitext(os.path.basename(path))[0]
            if base in used_names:      # 少数重名文件加序号区分
                base = f"{base}_{index}"
            used_names.add(base)

            # 1) 检测数据：图片硬链接 + YOLO 归一化标签（只保留 5 列）
            suffix = os.path.splitext(path)[1].lower() or ".jpg"
            detect_image = config.DETECT_DIR / "images" / split / f"{base}{suffix}"
            link_or_copy(path, detect_image)

            height, width = image.shape[:2]
            label_lines: list[str] = []
            multiple = len(annotations) > 1

            for plate_index, annotation in enumerate(annotations):
                x1, y1, x2, y2 = annotation.bbox
                label_lines.append(
                    f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                    f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
                )
                if split == "val" and annotation.text:
                    val_items.append({
                        "path": str(detect_image),
                        "bbox": [x1, y1, x2, y2],
                        "text": annotation.text,
                    })
                if not annotation.text:
                    continue

                # 2) 识别数据：裁剪车牌，过大的图先缩小以节省空间
                crop = crop_plate(image, annotation)
                if crop is None:
                    stats["skipped"] += 1
                    continue
                if max(crop.shape[:2]) > 320:
                    scale = 320 / max(crop.shape[:2])
                    crop = cv2.resize(crop, None, fx=scale, fy=scale,
                                      interpolation=cv2.INTER_AREA)

                crop_name = f"{base}_{plate_index}.jpg" if multiple else f"{base}.jpg"
                crop_map[(annotation.path, annotation.bbox)] = crop_name
                imwrite(config.REC_DIR / "images" / split / crop_name, crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
                stats[split] += 1

            (config.DETECT_DIR / "labels" / split / f"{base}.txt").write_text(
                "\n".join(label_lines) + "\n", encoding="utf-8"
            )

        # TSV 按（可能被重采样的）完整列表写出，重复行靠训练时的随机增强区分
        for annotation in items:
            name = crop_map.get((annotation.path, annotation.bbox))
            if name:
                texts[split].append((name, annotation.text))

    # 写入识别标签与固定字符表
    for split in ("train", "val"):
        with open(config.REC_DIR / "labels" / f"{split}.tsv", "w", encoding="utf-8") as f:
            for name, text in texts[split]:
                f.write(f"{name}\t{text}\n")

    chars = list(PLATE_CHARS)
    with open(config.CHARSET_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"chars": chars, "blank": 0, "num_classes": len(chars) + 1},
            f, ensure_ascii=False, indent=2,
        )

    # 评估用真值（检测标签不含文字，单独存一份）
    with open(config.VAL_ANNOTATIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(sorted(val_items, key=lambda item: item["path"]),
                  f, ensure_ascii=False, indent=2)

    # 检测数据集配置
    config.DATASET_YAML.write_text(
        f"path: {config.DETECT_DIR}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: plate\n",
        encoding="utf-8",
    )

    province = _province_dist(train_annotations)
    covered = [item for item in PROVINCES if province.get(item)]
    missing = [item for item in PROVINCES if not province.get(item)]

    summary = {
        "raw_roots": [str(root) for root in roots],
        "train": stats["train"],
        "train_rows": len(texts["train"]),
        "val": stats["val"],
        "skipped": stats["skipped"],
        "duplicated": duplicated,
        "charset_size": len(chars),
        "province_dist": dict(province.most_common()),
        "province_covered": covered,
        "province_missing": missing,
        "val_annotations": len(val_items),
        "plate_len_dist": dict(Counter(len(text) for _, text in texts["train"])),
    }
    with open(config.DATASET_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[完成] train={stats['train']} rows={len(texts['train'])} "
          f"val={stats['val']} skip={stats['skipped']}")
    print(f"[字符集] {len(chars)} 个字符（固定全集）")
    print(f"[省份] 覆盖 {len(covered)}/{len(PROVINCES)}："
          + " ".join(f"{province[key]}·{key}" for key in covered[:10]))
    if missing:
        print(f"[提示] 缺少省份样本：{''.join(missing)}；"
              "这些省份的识别会明显偏弱，建议补充对应数据")
    print(f"[长度分布] {summary['plate_len_dist']}")
    return summary


# ────────────────────────────── 训练：检测 ──────────────────────────────
def train_detect(args: argparse.Namespace) -> None:
    """训练 YOLOv8n 车牌检测模型。"""
    if not config.DATASET_YAML.exists():
        raise FileNotFoundError("找不到 data/detect/data.yaml，请先运行 scripts/cli.py prepare")

    # 把 ultralytics 的配置缓存放到项目目录，避免写用户主目录
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs"))

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(config.DATASET_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fraction=args.fraction,
        device=0,
        workers=4,
        project=str(ROOT / "runs"),
        name=args.name,
        patience=8,
        seed=42,
        exist_ok=True,
        plots=True,
    )

    best = ROOT / "runs" / args.name / "weights" / "best.pt"
    if best.exists():
        config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, config.DET_WEIGHTS)
        print(f"[完成] 最优权重已复制到 {config.DET_WEIGHTS}")

    metrics = model.val(data=str(config.DATASET_YAML), imgsz=args.imgsz, split="val", device=0)
    print(
        f"[验证] mAP50={metrics.box.map50:.4f} mAP50-95={metrics.box.map:.4f} "
        f"precision={metrics.box.mp:.4f} recall={metrics.box.mr:.4f}"
    )


# ────────────────────────────── 训练：识别 ──────────────────────────────
def _eval_rec(model, loader, charset, device) -> dict:
    """在验证集上计算整牌准确率与字符准确率。"""
    import torch
    from tqdm import tqdm

    from platelens.utils import levenshtein

    model.eval()
    exact = total = 0
    char_errors = char_total = 0

    with torch.no_grad():
        for images, targets, target_lens in tqdm(loader, desc="val", leave=False):
            images = images.to(device)
            logits = model(images)                       # T x B x C
            predictions = logits.argmax(2).transpose(0, 1)  # B x T

            offset = 0
            for index, prediction in enumerate(predictions):
                length = int(target_lens[index])
                gold_indices = targets[offset:offset + length].tolist()
                offset += length

                gold = "".join(charset.idx2char.get(int(i), "") for i in gold_indices)
                hyp = charset.decode(prediction.tolist())
                exact += int(gold == hyp)
                char_errors += levenshtein(gold, hyp)
                char_total += len(gold)
                total += 1

    return {
        "exact_acc": exact / max(total, 1),
        "char_acc": 1 - char_errors / max(char_total, 1),
        "num": total,
    }


def _sanitize_bn(model) -> int:
    """修复被异常 batch 污染的 BatchNorm running 统计量。

    训练时 BN 用 batch 统计，running 统计量被写坏后训练 loss 仍然正常，
    但 eval 模式会全部输出 NaN、准确率归零，因此每轮评估前做一次兜底重置。
    """
    import torch

    fixed = 0
    for module in model.modules():
        if not isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            continue
        if not torch.isfinite(module.running_mean).all():
            module.running_mean.zero_()
            fixed += 1
        if not torch.isfinite(module.running_var).all() or (module.running_var < 0).any():
            module.running_var.fill_(1.0)
            fixed += 1
    return fixed


def train_rec(args: argparse.Namespace) -> None:
    """训练 CRNN + CTC 车牌字符识别模型。"""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
    from tqdm import tqdm

    from platelens.data import Charset, PlateRecDataset, ctc_collate
    from platelens.utils import CRNN

    rec_h = args.rec_h or config.REC_IMG_H
    rec_w = args.rec_w or config.REC_IMG_W
    print(f"[输入尺寸] {rec_h}×{rec_w}")

    if not config.CHARSET_PATH.exists():
        raise FileNotFoundError("找不到字符表，请先运行 scripts/cli.py prepare")

    charset = Charset.load(str(config.CHARSET_PATH))
    train_dataset = PlateRecDataset(
        str(config.REC_DIR / "images" / "train"),
        str(config.REC_DIR / "labels" / "train.tsv"),
        charset, train=True, img_h=rec_h, img_w=rec_w,
    )
    val_dataset = PlateRecDataset(
        str(config.REC_DIR / "images" / "val"),
        str(config.REC_DIR / "labels" / "val.tsv"),
        charset, train=False, img_h=rec_h, img_w=rec_w,
    )
    if args.subset:
        train_dataset = Subset(train_dataset, range(min(args.subset, len(train_dataset))))
        val_dataset = Subset(val_dataset, range(min(max(1, args.subset // 5), len(val_dataset))))

    print(f"[数据] train={len(train_dataset)} val={len(val_dataset)} 类别数={charset.num_classes}")

    use_cuda = torch.cuda.is_available()
    sampler = None
    if args.street_weight > 1.0 and not args.subset:
        weights = [
            1.0 if name.startswith("cbl_") else args.street_weight
            for name, _ in train_dataset.samples
        ]
        sampler = WeightedRandomSampler(
            weights, num_samples=len(weights), replacement=True
        )
        street = sum(1 for name, _ in train_dataset.samples if name.startswith("ccpd_"))
        share = street * args.street_weight / sum(weights)
        print(f"[采样] 街景样本 {street} 条 × {args.street_weight} "
              f"→ 每轮抽样占比 {share:.1%}（训练集本身不变）")

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch,
        shuffle=sampler is None, sampler=sampler,
        num_workers=args.workers, pin_memory=use_cuda,
        collate_fn=ctc_collate, drop_last=True,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=use_cuda, collate_fn=ctc_collate,
    )

    street_loader = None
    if args.street_val:
        base = Path(args.street_val)
        street_dataset = PlateRecDataset(
            str(base / "images"), str(base / "labels.tsv"),
            charset, train=False, img_h=rec_h, img_w=rec_w,
        )
        street_loader = DataLoader(
            street_dataset, batch_size=args.batch, shuffle=False,
            num_workers=args.workers, pin_memory=use_cuda, collate_fn=ctc_collate,
        )
        print(f"[模型选择] 按街景验证集 {len(street_dataset)} 张挑选最优权重")

    device = torch.device("cuda" if use_cuda else "cpu")
    model = CRNN(charset.num_classes).to(device)
    if args.init:
        checkpoint = torch.load(args.init, map_location="cpu", weights_only=False)
        if checkpoint.get("chars") and list(checkpoint["chars"]) != list(charset.chars):
            raise ValueError(f"热启动权重的字符表与 charset.json 不一致：{args.init}")
        model.load_state_dict(checkpoint["state_dict"])
        print(f"[热启动] {args.init} (epoch={checkpoint.get('epoch')}, "
              f"exact={checkpoint.get('exact_acc')})")

    criterion = nn.CTCLoss(blank=charset.blank, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr,
        total_steps=max(1, args.epochs * len(train_loader)),
        pct_start=0.15, div_factor=10, final_div_factor=100,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    history: list[dict] = []
    best_acc = -1.0
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.time()
        total_loss = 0.0
        nan_batches = 0

        for images, targets, target_lens in tqdm(
            train_loader, desc=f"epoch {epoch}/{args.epochs}"
        ):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            # bf16 与 fp32 指数范围相同，不会像 fp16 那样溢出成 inf/NaN
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                logits = model(images)
                input_lens = torch.full(
                    (images.size(0),), logits.size(0),
                    dtype=torch.long, device=device,
                )
                loss = criterion(logits, targets, input_lens, target_lens)

            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                # 异常 batch 直接跳过，否则会污染权重与 BatchNorm running 统计量
                scaler.update()
                scheduler.step()
                nan_batches += 1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        average_loss = total_loss / max(len(train_loader) - nan_batches, 1)
        fixed = _sanitize_bn(model)
        metrics = _eval_rec(model, val_loader, charset, device)
        # 有街景验证集时按它选模型：线上输入是检测框裁剪，跟干净裁剪图不是同一分布
        select_acc = metrics["exact_acc"]
        street_note = ""
        if street_loader is not None:
            street = _eval_rec(model, street_loader, charset, device)
            metrics["street_exact_acc"] = street["exact_acc"]
            metrics["street_char_acc"] = street["char_acc"]
            select_acc = street["exact_acc"]
            street_note = f" 街景={street['exact_acc']:.4f}/{street['char_acc']:.4f}"
        elapsed = time.time() - started
        print(
            f"[epoch {epoch}] loss={average_loss:.4f} "
            f"exact={metrics['exact_acc']:.4f} char={metrics['char_acc']:.4f} "
            f"time={elapsed:.1f}s{street_note}"
            + (f" 跳过异常batch={nan_batches}" if nan_batches else "")
            + (f" 修复BN={fixed}" if fixed else "")
        )
        history.append({"epoch": epoch, "loss": average_loss, "time": elapsed, **metrics})

        if select_acc > best_acc:
            best_acc = select_acc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "chars": charset.chars,
                    "img_h": rec_h,
                    "img_w": rec_w,
                    "exact_acc": metrics["exact_acc"],
                    "street_acc": metrics.get("street_exact_acc"),
                    "epoch": epoch,
                },
                args.out,
            )
            print(f"  -> 保存最优模型 {args.out} (选模型指标={best_acc:.4f})")

    with open(config.CRNN_HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"[完成] 最佳验证整牌准确率 = {best_acc:.4f}")
    print(f"[历史] 训练曲线已写入 {config.CRNN_HISTORY_PATH}")


# ────────────────────────────── 评估 ──────────────────────────────
def run_evaluate(args: argparse.Namespace) -> None:
    from platelens.engine import (
        PlateRecognizer,
        evaluate,
        evaluate_rec,
        load_val_annotations,
        save_result,
    )

    recognizer = PlateRecognizer(conf_threshold=args.conf, rec_weights=args.rec_weights)
    print(f"[模型] 设备={recognizer.device} 识别验证准确率={recognizer.rec_accuracy:.4f}")

    result = evaluate(recognizer, num=args.num, conf=args.conf, seed=args.seed)
    try:
        result["rec_eval"] = evaluate_rec(
            recognizer, num=args.rec_num, seed=args.seed
        )
    except RuntimeError as exc:          # 识别验证集未准备时只跳过这一块
        print(f"[跳过] 识别验证集评估：{exc}")
        result["rec_eval"] = {}
    save_result(result)

    print(json.dumps(
        {key: value for key, value in result.items()
         if key not in ("wrong_examples", "rec_eval")},
        ensure_ascii=False, indent=2,
    ))

    rec = result["rec_eval"]
    if rec:
        print(
            f"\n[识别验证集] {rec['num_images']} 张裁剪车牌"
            f" 整牌准确率={rec['plate_exact_acc']:.4f} 字符准确率={rec['char_acc']:.4f}"
        )
        for label, groups in (("省份", rec["by_province"]), ("长度", rec["by_length"])):
            worst = sorted(groups.items(), key=lambda kv: kv[1]["exact_acc"])[:3]
            print(f"  {label}最差：" + "，".join(
                f"{key} {acc['exact_acc']:.2%}（{acc['num']} 张）" for key, acc in worst
            ))

    for title, items in (("端到端", result["wrong_examples"]),
                         ("识别", rec.get("wrong_examples", []))):
        if not items:
            continue
        print(f"\n[典型错误 · {title}]")
        for item in items[:5]:
            print(f"  真值 {item['gt']}  预测 {item['pred']}")

    print(f"\n[输出] 评估结果已保存到 {config.EVALUATION_PATH}")

    # 保存带检测框的可视化结果
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for index, annotation in enumerate(load_val_annotations()[: args.demos]):
        image = imread(annotation.path)
        if image is None:
            continue
        plates = recognizer.recognize(image, conf=args.conf)
        imwrite(config.OUTPUT_DIR / f"demo_{index}.jpg", recognizer.draw(image, plates))
    print(f"[输出] 可视化样例已保存到 {config.OUTPUT_DIR}")


# ────────────────────────────── 入口 ──────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="PlateLens 数据 / 训练 / 评估工具")
    sub = parser.add_subparsers(dest="task", required=True)

    p_prepare = sub.add_parser("prepare", help="把 YOLO 数据集整理为训练集 / 验证集")
    p_prepare.add_argument("--raw", action="append", default=[],
                           help="YOLO 数据集目录，可重复传多个（默认 data/raw）")
    p_prepare.add_argument("--limit", type=int, default=0, help="只处理前 N 张（调试）")
    p_prepare.add_argument("--val-ratio", type=float, default=0.08, help="验证集占比")
    p_prepare.add_argument("--seed", type=int, default=42)
    p_prepare.add_argument("--province-cap", type=int, default=0,
                           help="单省最多样本数，0 表示不限制（大省下采样）")
    p_prepare.add_argument("--province-min", type=int, default=0,
                           help="单省最少样本数，0 表示不补（小省重复采样）")

    p_detect = sub.add_parser("detect", help="训练 YOLOv8 车牌检测模型")
    p_detect.add_argument("--epochs", type=int, default=15)
    p_detect.add_argument("--imgsz", type=int, default=512)
    p_detect.add_argument("--batch", type=int, default=24)
    p_detect.add_argument("--fraction", type=float, default=1.0, help="使用的训练集比例")
    p_detect.add_argument("--name", default="plate_detect", help="runs 下的实验名")
    p_detect.add_argument(
        "--model",
        default=str(config.PRETRAINED_DET) if config.PRETRAINED_DET.exists() else "yolov8n.pt",
        help="初始化权重",
    )

    p_rec = sub.add_parser("rec", help="训练 CRNN 车牌识别模型")
    p_rec.add_argument("--epochs", type=int, default=30)
    p_rec.add_argument("--batch", type=int, default=128)
    p_rec.add_argument("--lr", type=float, default=1e-3)
    p_rec.add_argument("--workers", type=int, default=4)
    p_rec.add_argument("--subset", type=int, default=0, help="只用前 N 条训练（调试）")
    p_rec.add_argument("--out", default=str(config.REC_WEIGHTS))
    p_rec.add_argument("--init", default="", help="热启动权重路径，用于微调")
    p_rec.add_argument("--street-val", default="",
                       help="街景验证集目录（含 images/ 与 labels.tsv），按它挑选最优权重")
    p_rec.add_argument("--rec-h", type=int, default=0, help="识别输入高度，0 表示用配置默认")
    p_rec.add_argument("--rec-w", type=int, default=0, help="识别输入宽度，0 表示用配置默认")
    p_rec.add_argument(
        "--street-weight", type=float, default=1.0,
        help="街景裁剪样本（ccpd_ 前缀）的采样权重，1 表示不加权",
    )

    p_eval = sub.add_parser("evaluate", help="在验证集上评估端到端效果")
    p_eval.add_argument("--num", type=int, default=0, help="街景图评估数量，0 表示全部")
    p_eval.add_argument("--rec-num", type=int, default=0,
                        help="识别验证集评估数量，0 表示全部（1,550 张）")
    p_eval.add_argument("--conf", type=float, default=config.DEFAULT_CONF)
    p_eval.add_argument("--rec-weights", default=str(config.REC_WEIGHTS),
                        help="识别权重路径，可用于对比不同训练版本")
    p_eval.add_argument("--seed", type=int, default=7)
    p_eval.add_argument("--demos", type=int, default=6, help="保存几张可视化结果")

    args = parser.parse_args()

    if args.task == "prepare":
        prepare(raw_dirs=args.raw, limit=args.limit, val_ratio=args.val_ratio,
                seed=args.seed, province_cap=args.province_cap,
                province_min=args.province_min)
        print("\n下一步：python scripts/cli.py detect   与   python scripts/cli.py rec")
    elif args.task == "detect":
        train_detect(args)
    elif args.task == "rec":
        train_rec(args)
    else:
        run_evaluate(args)


if __name__ == "__main__":
    main()
