#!/usr/bin/env python3
import argparse
import json
import logging
import os
import time
from collections import OrderedDict
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

# 引入自定義模組
from models.mamba_vision import *
from data_loader import PDDDataset 

from timm.models import create_model, load_checkpoint
from timm.data import create_loader, resolve_data_config
from timm.utils import setup_default_logging, AverageMeter

# 用於計算 FLOPs
try:
    from fvcore.nn import FlopCountAnalysis
    has_fvcore = True
except ImportError:
    has_fvcore = False

_logger = logging.getLogger('validate')

def _parse_args():
    parser = argparse.ArgumentParser(description='PDD271 Validation with Confusion Matrix')
    parser.add_argument('data', metavar='DIR', help='圖片根目錄')
    parser.add_argument('--list-path', default='./split/test.txt', type=str, help='TXT 清單路徑')
    parser.add_argument('--checkpoint', default='', type=str, help='權重檔路徑')
    parser.add_argument('--model', default='mamba_vision_L2', type=str)
    parser.add_argument('--num-classes', type=int, default=271)
    parser.add_argument('-b', '--batch-size', default=32, type=int)
    parser.add_argument('-j', '--workers', default=4, type=int)
    parser.add_argument('--img-size', default=224, type=int)
    parser.add_argument('--amp', action='store_true', default=True)
    parser.add_argument('--output-dir', default='./results', type=str, help='結果儲存目錄')
    return parser.parse_args()

def validate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = args.amp 
    
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # 1. 建立模型
    model = create_model(args.model, pretrained=False, num_classes=args.num_classes)
    if args.checkpoint:
        load_checkpoint(model, args.checkpoint)
    model = model.to(device)

    # 計算參數量與理論 FLOPs
    total_params = sum(p.numel() for p in model.parameters())
    flops_str = "N/A"
    gflops = 0
    if has_fvcore:
        dummy_input = torch.randn(1, 3, args.img_size, args.img_size).to(device)
        flops_analyser = FlopCountAnalysis(model, dummy_input)
        flops_analyser.unsupported_ops_warnings(False)
        gflops = flops_analyser.total() / 1e9
        flops_str = f"{gflops:.2f} G"

    # 2. 準備數據
    dataset = PDDDataset(args.list_path, transform=None)
    data_config = resolve_data_config(vars(args), model=model)
    loader = create_loader(
        dataset, input_size=(3, args.img_size, args.img_size),
        batch_size=args.batch_size, use_prefetcher=True,
        interpolation=data_config['interpolation'], mean=data_config['mean'],
        std=data_config['std'], num_workers=args.workers, crop_pct=1.0, device=device
    )

    # 3. 執行推理
    all_preds, all_targets = [], []
    model.eval()
    batch_time = AverageMeter()
    
    _logger.info(f'==> 開始驗證 {len(dataset)} 張圖片...')
    with torch.no_grad():
        end = time.time()
        for batch_idx, (input, target) in enumerate(loader):
            input, target = input.to(device), target.to(device)
            with torch.cuda.amp.autocast(enabled=use_amp):
                output = model(input)
            
            preds = output.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(target.cpu().numpy())

            batch_time.update(time.time() - end)
            end = time.time()

    # 4. 指標計算
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    acc = accuracy_score(all_targets, all_preds) * 100
    f1 = f1_score(all_targets, all_preds, average='macro') * 100

    # 5. [新增] 詳細分析與繪圖
    # 嘗試獲取類別標籤名稱 (若 Dataset 無 classes 屬性則用編號)
    class_names = getattr(dataset, 'classes', [str(i) for i in range(args.num_classes)])
    
    # 儲存完整的 Classification Report
    report = classification_report(all_targets, all_preds, target_names=class_names, digits=4)
    report_path = os.path.join(args.output_dir, f'report_{args.model}.txt')
    with open(report_path, 'w') as f:
        f.write(report)
    _logger.info(f"詳細報告已儲存至: {report_path}")

    # 找出 F1-score 最差的 20 個類別繪製混淆矩陣
    report_dict = classification_report(all_targets, all_preds, target_names=class_names, output_dict=True)
    class_stats = {k: v['f1-score'] for k, v in report_dict.items() if isinstance(v, dict) and k in class_names}
    worst_20_classes = sorted(class_stats, key=class_stats.get)[:20]
    
    # 取得這些類別在 confusion matrix 中的索引位置
    indices = [class_names.index(c) for c in worst_20_classes]
    cm = confusion_matrix(all_targets, all_preds, labels=indices)

    plt.figure(figsize=(16, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlGnBu', 
                xticklabels=worst_20_classes, yticklabels=worst_20_classes)
    plt.title(f'Top 20 Worst Classes Confusion Matrix\n(Model: {args.model}, Macro-F1: {f1:.2f}%)')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.xticks(rotation=45)
    
    cm_path = os.path.join(args.output_dir, f'cm_worst20_{args.model}.png')
    plt.savefig(cm_path)
    _logger.info(f"混淆矩陣圖已儲存至: {cm_path}")

    # 計算實測吞吐量與 TOPS
    throughput = len(dataset) / batch_time.sum
    actual_tops = (gflops * 2 * throughput) / 1000 if gflops > 0 else 0

    results = OrderedDict(
        model=args.model,
        accuracy=f"{acc:.2f}%",
        f1_score=f"{f1:.2f}%",
        param_count=f"{total_params / 1e6:.2f} M",
        flops_theory=flops_str,
        throughput=f"{throughput:.2f} img/sec",
        actual_tops=f"{actual_tops:.4f} TOPS",
        total_samples=len(all_targets)
    )

    return results

def main():
    setup_default_logging()
    args = _parse_args()
    try:
        results = validate(args)
        print(f'\n' + '='*40)
        print(f'      MambaVision 效能報告 ({args.model})')
        print('='*40)
        print(json.dumps(results, indent=4))
        print('='*40)
    except Exception as e:
        _logger.error(f'發生錯誤: {e}')
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()