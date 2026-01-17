import argparse
import os
import logging
import yaml
import sys
import torch
import torch.nn as nn
from timm.models import create_model
from timm import utils
from timm.optim import create_optimizer_v2
from timm.scheduler import create_scheduler

# 確保當前目錄在 Python 路徑中，以便正確載入 models 和 data_loader
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 修正後的引入方式
try:
    from models.mamba_vision import *
    from data_loader import get_custom_data_loaders
except ImportError as e:
    print(f"引入失敗: {e}")
    print("請確保執行目錄在 /mnt/c/Users/msp/MambaVision/mambavision")

_logger = logging.getLogger('train')

def _parse_args():
    parser = argparse.ArgumentParser(description='MambaVision PDD271 Fine-tuning')
    # 路徑與檔案設定
    parser.add_argument('--data_dir', default='.', type=str, help='圖片根目錄')
    parser.add_argument('--train_list', default='./split/train.txt', type=str)
    parser.add_argument('--val_list', default='./split/valid.txt', type=str)
    parser.add_argument('--output', default='./outputs', type=str, help='結果儲存路徑')
    
    # 訓練超參數
    parser.add_argument('--model', default='mamba_vision_T', type=str, help='MambaVision Tiny 適合 3060')
    parser.add_argument('--batch-size', default=16, type=int, help='若顯存不足請調至 8')
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--lr', default=5e-5, type=float, help='微調建議學習率')
    parser.add_argument('--weight-decay', default=0.05, type=float)
    parser.add_argument('--sched', default='cosine', type=str) 
    parser.add_argument('--amp', action='store_true', default=True, help='開啟混合精度')

    # 加入 scheduler 需要的額外參數避免報錯
    parser.add_argument('--min-lr', type=float, default=1e-6)
    parser.add_argument('--warmup-lr', type=float, default=1e-6)
    parser.add_argument('--warmup-epochs', type=int, default=5)
    parser.add_argument('--decay-epochs', type=int, default=30)
    parser.add_argument('--decay-rate', type=float, default=0.1)

    args = parser.parse_args()
    return args

def validate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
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
    _logger.info("==> 正在讀取資料集與標籤...")
    train_loader, val_loader, nb_classes = get_custom_data_loaders(
        image_root=args.data_dir,
        train_list=args.train_list,
        val_list=args.val_list,
        batch_size=args.batch_size,
        num_workers=4
    )
    
    _logger.info(f"==> 偵測到類別總數: {nb_classes}")

    # 2. 建立模型
    _logger.info(f"==> 建立模型: {args.model}")
    model = create_model(
        args.model,
        pretrained=True, 
        num_classes=nb_classes
    )
    model.to(device)

    # 3. 優化器與調度器
    optimizer = create_optimizer_v2(model, opt='adamw', lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler, _ = create_scheduler(args, optimizer)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler() if args.amp else None

    # 4. 訓練流程
    best_acc = 0.0
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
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
            
            train_loss += loss.item()

            if batch_idx % 20 == 0:
                print(f"Epoch {epoch} [{batch_idx}/{len(train_loader)}] Loss: {loss.item():.4f}")

        # 更新學習率 (timm scheduler 通常在每輪結束更新)
        lr_scheduler.step(epoch)

        # 驗證
        val_acc = validate(model, val_loader, device)
        _logger.info(f"--- 輪次 {epoch} 驗證準確率: {val_acc:.2f}% ---")

        # 儲存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs(args.output, exist_ok=True)
            save_path = os.path.join(args.output, f'{args.model}_best.pth')
            torch.save(model.state_dict(), save_path)
            _logger.info(f"儲存新的最佳模型至 {save_path}")

if __name__ == '__main__':
    main()