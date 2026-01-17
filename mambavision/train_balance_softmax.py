import argparse
import os
import logging
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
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

# --- 2025 現代主流：Balanced Softmax Loss ---
class BalancedSoftmax(nn.Module):
    """ 
    基於 ICLR 2021 Logit Adjustment 與 NeurIPS 2020 Balanced Softmax。
    透過對 Logit 進行統計偏移，解決長尾分佈下模型對多數類的偏見。
    """
    def __init__(self, cls_num_list):
        super(BalancedSoftmax, self).__init__()
        cls_num_list = torch.cuda.FloatTensor(cls_num_list)
        # 先驗分佈 pi_j
        self.prior = cls_num_list / cls_num_list.sum()

    def forward(self, logit, target):
        # 公式：logit + log(prior)
        # 樣本越少的類別，prior 越小，log(prior) 是更大的負數，強制模型提高該類輸出的信心
        adjusted_logit = logit + torch.log(self.prior + 1e-9)
        return F.cross_entropy(adjusted_logit, target)

def _parse_args():
    parser = argparse.ArgumentParser(description='MambaVision 2025 Advanced Training')
    # 檔案路徑
    parser.add_argument('--data_dir', default='.', type=str)
    parser.add_argument('--train_list', default='./split/train.txt', type=str)
    parser.add_argument('--val_list', default='./split/valid.txt', type=str)
    parser.add_argument('--output', default='./outputs', type=str)
    
    # 模型參數
    parser.add_argument('--model', default='mamba_vision_T', type=str)
    parser.add_argument('--num-classes', type=int, default=271)
    parser.add_argument('--img-size', type=int, default=224)
    parser.add_argument('--pretrained', action='store_true', default=True)
    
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

    return parser.parse_args()

def validate(model, loader, device):
    model.eval()
    all_preds, all_targets = [], []
    val_pbar = tqdm(loader, desc="Validating", leave=False)
    with torch.no_grad():
        for inputs, targets in val_pbar:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            all_preds.extend(outputs.max(1)[1].cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    acc = 100. * np.sum(np.array(all_preds) == np.array(all_targets)) / len(all_targets)
    f1 = f1_score(all_targets, all_preds, average='macro')
    return acc, f1

def main():
    utils.setup_default_logging()
    args = _parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _logger.info(f"==> 使用設備: {device}")

    # 1. 載入資料
    train_loader, val_loader, _ = get_custom_data_loaders(
        image_root=args.data_dir, train_list=args.train_list, 
        val_list=args.val_list, batch_size=args.batch_size, num_workers=4
    )

    # 2. 統計類別數量以計算 Balanced Softmax
    all_labels = []
    with open(args.train_list, 'r') as f:
        for line in f:
            try:
                # 假設格式為 PDD271/Sample/LabelID/Image.jpg
                label = int(line.strip().split('/')[-2])
                all_labels.append(label)
            except: continue
    
    label_counts = Counter(all_labels)
    cls_num_list = [label_counts[i] if label_counts[i] > 0 else 1 for i in range(args.num_classes)]
    _logger.info(f"==> 已解析 {len(all_labels)} 個訓練樣本，類別數: {args.num_classes}")

    # 3. 建立模型
    _logger.info(f"==> 建立模型: {args.model}")
    model = create_model(args.model, pretrained=args.pretrained, num_classes=args.num_classes, img_size=args.img_size)
    model.to(device)

    # 4. 優化器與 Loss 初始化
    optimizer = create_optimizer_v2(model, opt='adamw', lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler, _ = create_scheduler(args, optimizer)
    
    # 準備兩種 Loss 進行兩階段訓練
    standard_loss = nn.CrossEntropyLoss()
    balanced_loss = BalancedSoftmax(cls_num_list=cls_num_list)
    
    scaler = torch.cuda.amp.GradScaler() if args.amp else None

    # 5. 訓練流程
    best_f1 = 0.0
    os.makedirs(args.output, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        
        # --- 兩階段自動切換邏輯 ---
        # 前 10 輪使用標準 CE (特徵穩定期)，之後切換至 Balanced Softmax (F1 衝刺期)
        if epoch < 10:
            current_criterion = standard_loss
            loss_mode = "Standard CE"
        else:
            current_criterion = balanced_loss
            loss_mode = "Balanced Softmax"

        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch} [{loss_mode}]")
        
        for batch_idx, (inputs, targets) in pbar:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast(enabled=args.amp):
                outputs = model(inputs)
                loss = current_criterion(outputs, targets)
            
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            
            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "LR": f"{optimizer.param_groups[0]['lr']:.6f}"})

        # 更新學習率
        lr_scheduler.step(epoch)

        # 執行驗證
        acc, f1 = validate(model, val_loader, device)
        _logger.info(f"--- Epoch {epoch} | Acc: {acc:.2f}% | Macro-F1: {f1:.4f} ---")

        # --- 儲存邏輯 ---
        # 1. 儲存最佳模型 (依據 F1-Score)
        if f1 > best_f1:
            best_f1 = f1
            save_path = os.path.join(args.output, f'{args.model}_best_f1.pth')
            torch.save(model.state_dict(), save_path)
            _logger.info(f"==> 儲存新的最佳 F1 模型: {save_path}")

        # 2. 每 10 輪備份一次 (定期儲存)
        if (epoch + 1) % 10 == 0:
            ckpt_path = os.path.join(args.output, f'{args.model}_ep{epoch+1}.pth')
            torch.save(model.state_dict(), ckpt_path)
            _logger.info(f"==> 定期備份已完成: {ckpt_path}")

    _logger.info(f"訓練結束! 最佳 Macro-F1: {best_f1:.4f}")

if __name__ == '__main__':
    main()