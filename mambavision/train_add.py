import argparse
import os
import logging
import sys
import torch
import torch.nn as nn
import numpy as np
from collections import Counter
from sklearn.metrics import f1_score
from tqdm import tqdm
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
    parser = argparse.ArgumentParser(description='MambaVision Plant Recognition Fine-tuning')
    # 基礎路徑
    parser.add_argument('--data_dir', default='.', type=str, help='圖片根目錄')
    parser.add_argument('--train_list', default='./split/train.txt', type=str)
    parser.add_argument('--val_list', default='./split/valid.txt', type=str)
    parser.add_argument('--output', default='./outputs', type=str, help='結果儲存路徑')
    
    # 模型參數
    parser.add_argument('--model', default='mamba_vision_T', type=str)
    parser.add_argument('--num-classes', type=int, default=271, help='類別數量')
    parser.add_argument('--img-size', type=int, default=224, help='輸入解析度')
    parser.add_argument('--pretrained', action='store_true', default=False, help='載入預訓練權重')
    
    # 訓練超參數
    parser.add_argument('--batch-size', default=16, type=int)
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--lr', default=5e-5, type=float)
    parser.add_argument('--weight-decay', default=0.05, type=float)
    parser.add_argument('--sched', default='cosine', type=str) 
    parser.add_argument('--amp', action='store_true', default=True)

    # Scheduler 參數
    parser.add_argument('--min-lr', type=float, default=1e-6)
    parser.add_argument('--warmup-lr', type=float, default=1e-6)
    parser.add_argument('--warmup-epochs', type=int, default=5)
    parser.add_argument('--decay-epochs', type=int, default=30)
    parser.add_argument('--decay-rate', type=float, default=0.1)

    args = parser.parse_args()
    return args

def validate(model, loader, device):
    model.eval()
    all_preds = []
    all_targets = []
    
    val_pbar = tqdm(loader, desc="Validating", leave=False)
    with torch.no_grad():
        for inputs, targets in val_pbar:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    acc = 100. * np.sum(np.array(all_preds) == np.array(all_targets)) / len(all_targets)
    f1 = f1_score(all_targets, all_preds, average='macro')
    return acc, f1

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
    # 使用 args 指定的類別數或自動偵測
    classes = args.num_classes if args.num_classes else nb_classes
    _logger.info(f"==> 訓練類別總數: {classes}")

    # 2. 從路徑解析標籤並計算權重 (解決 0 分問題)
    _logger.info("==> 正在從路徑解析標籤以計算類別權重...")
    all_labels = []
    with open(args.train_list, 'r') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = line.split('/')
            try:
                # 針對 PDD271/Sample/103/DSC04684.JPG 格式，取倒數第二段
                label = int(parts[-2])
                all_labels.append(label)
            except (ValueError, IndexError):
                continue

    if not all_labels:
        _logger.error("無法解析任何標籤，請檢查 train.txt 格式！")
        return

    label_counts = Counter(all_labels)
    # 計算平衡權重
    weights = [len(all_labels) / (classes * label_counts[i]) if label_counts[i] > 0 else 1.0 for i in range(classes)]
    class_weights = torch.FloatTensor(weights).to(device)

    # 3. 建立模型
    _logger.info(f"==> 建立模型: {args.model} (Size: {args.img_size})")
    model = create_model(
        args.model, 
        pretrained=args.pretrained, 
        num_classes=classes,
        img_size=args.img_size
    )
    model.to(device)

    # 4. 優化器與調度器
    optimizer = create_optimizer_v2(model, opt='adamw', lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler, _ = create_scheduler(args, optimizer)
    
    # 帶入權重的損失函數
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scaler = torch.cuda.amp.GradScaler() if args.amp else None

    # 5. 訓練流程
    best_f1 = 0.0
    os.makedirs(args.output, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        train_pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}")
        
        for batch_idx, (inputs, targets) in train_pbar:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            
            if scaler:
                with torch.cuda.amp.autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

            # 更新進度條資訊
            train_pbar.set_postfix({"Loss": f"{loss.item():.4f}", "LR": f"{optimizer.param_groups[0]['lr']:.6f}"})

        lr_scheduler.step(epoch)

        # 執行驗證
        val_acc, val_f1 = validate(model, val_loader, device)
        _logger.info(f"--- Epoch {epoch} 結束 | Acc: {val_acc:.2f}% | Macro-F1: {val_f1:.4f} ---")

        # 儲存最佳模型 (以 F1 為準)
        if val_f1 > best_f1:
            best_f1 = val_f1
            save_path = os.path.join(args.output, f'{args.model}_best_f1.pth')
            torch.save(model.state_dict(), save_path)
            _logger.info(f"==> 儲存新的最佳模型 (F1: {val_f1:.4f})")

        # 每 10 輪備份一次
        if (epoch + 1) % 10 == 0:
            ckpt_path = os.path.join(args.output, f'{args.model}_ep{epoch+1}.pth')
            torch.save(model.state_dict(), ckpt_path)

if __name__ == '__main__':
    main()