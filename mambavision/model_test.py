#!/usr/bin/env python3
import argparse
import os
import logging
import json
import sys
import time
import torch
import torch.nn as nn
import numpy as np
from timm.models import create_model
from timm import utils
from timm.optim import create_optimizer_v2
from timm.scheduler import create_scheduler

# 確保路徑正確
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from models.mamba_vision import *
    from data_loader import get_custom_data_loaders
except ImportError as e:
    print(f"引入失敗: {e}")

_logger = logging.getLogger('train')

def _parse_args():
    parser = argparse.ArgumentParser(description='MambaVision PDD271 Fine-tuning (Balanced)')
    # 路徑與檔案設定
    parser.add_argument('--data_dir', default='.', type=str, help='圖片根目錄')
    parser.add_argument('--train_list', default='./split/train.txt', type=str)
    parser.add_argument('--val_list', default='./split/valid.txt', type=str)
    parser.add_argument('--output', default='./outputs', type=str, help='結果儲存路徑')
    
    # 訓練超參數
    parser.add_argument('--model', default='mamba_vision_B', type=str, help='模型型號')
    parser.add_argument('--batch-size', default=8, type=int, help='3060 建議設為 8')
    parser.add_argument('--epochs', default=50, type=int)
    parser.add_argument('--lr', default=2e-5, type=float, help='微調建議學習率')
    parser.add_argument('--weight-decay', default=0.05, type=float)
    parser.add_argument('--sched', default='cosine', type=str) 
    parser.add_argument('--amp', action='store_true', default=True, help='開啟混合精度')

    # Scheduler 參數
    parser.add_argument('--min-lr', type=float, default=1e-6)
    parser.add_argument('--warmup-lr', type=float, default=1e-6)
    parser.add_argument('--warmup-epochs', type=int, default=5)
    parser.add_argument('--decay-epochs', type=int, default=30)
    parser.add_argument('--decay-rate', type=float, default=0.1)

    args = parser.parse_args()
    return args

def calculate_class_weights(list_path, num_classes, device):
    """
    修正版：讀取 train.txt 計算類別權重
    使用 parts[-1] 以避免路徑中包含空格或括號導致切割錯誤
    """
    _logger.info(f"==> 正在掃描 {list_path} 計算類別權重...")
    counts = torch.zeros(num_classes)
    with open(list_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    # 取最後一項作為標籤，應對路徑中的特殊字元
                    label = int(parts[-1])
                    counts[label] += 1
                except ValueError:
                    # 如果最後一項不是整數，跳過該行
                    continue
    
    # 避免除以零
    counts = torch.clamp(counts, min=1.0)
    # 計算權重：總樣本 / (類別數 * 各類樣本數)
    weights = counts.sum() / (num_classes * counts)
    return weights.to(device)

def validate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            with torch.cuda.amp.autocast(): 
                outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return 100. * correct / total

def main():
    utils.setup_default_logging()
    args = _parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _logger.info(f"==> 使用設備: {device}")

    # 1. 載入數據集
    train_loader, val_loader, nb_classes = get_custom_data_loaders(
        image_root=args.data_dir,
        train_list=args.train_list,
        val_list=args.val_list,
        batch_size=args.batch_size,
        num_workers=4
    )
    _logger.info(f"==> 類別總數: {nb_classes}")

    # 2. 建立模型 (MambaVision)
    # 論文指出 MambaVision 採用層次化架構，前兩段為 CNN，後兩段為 Mamba/Transformer 混合 [cite: 136, 137]
    _logger.info(f"==> 建立模型: {args.model}")
    model = create_model(args.model, pretrained=True, num_classes=nb_classes)
    model.to(device)

    # 3. 計算權重並定義 Loss
    # 加入 Label Smoothing 是 MambaVision 訓練論文推薦的標準配方 
    class_weights = calculate_class_weights(args.train_list, nb_classes, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    _logger.info("==> 已啟用加權交叉熵損失 (Weighted Loss) 與標籤平滑 (Label Smoothing)")

    # 4. 優化器與調度器
    optimizer = create_optimizer_v2(model, opt='adamw', lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler, _ = create_scheduler(args, optimizer)
    scaler = torch.cuda.amp.GradScaler() if args.amp else None

    # 5. 訓練流程
    best_acc = 0.0
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast(enabled=args.amp):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            
            train_loss += loss.item()

            if batch_idx % 50 == 0:
                print(f"Epoch {epoch} [{batch_idx}/{len(train_loader)}] Loss: {loss.item():.4f}")

        lr_scheduler.step(epoch)

        # 驗證
        val_acc = validate(model, val_loader, device)
        _logger.info(f"--- 輪次 {epoch} 驗證準確率: {val_acc:.2f}% ---")

        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs(args.output, exist_ok=True)
            save_path = os.path.join(args.output, f'{args.model}_best.pth')
            torch.save(model.state_dict(), save_path)
            _logger.info(f"儲存新的最佳模型至 {save_path}")

if __name__ == '__main__':
    main()