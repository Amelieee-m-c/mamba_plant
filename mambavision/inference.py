import torch
import torch.nn.functional as F
from PIL import Image
from timm.models import create_model
from timm.data import create_transform, resolve_data_config
from sklearn.metrics import f1_score, accuracy_score
import numpy as np
import os

# 引入 MambaVision 架構 [cite: 3, 12]
from models.mamba_vision import * # 用於計算 FLOPs [cite: 285]
try:
    from fvcore.nn import FlopCountAnalysis
    has_fvcore = True
except ImportError:
    has_fvcore = False

def run_inference(img_path, model, transform, device):
    """預測單張圖片"""
    img = Image.open(img_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
        # 轉為機率 [cite: 262]
        probs = F.softmax(output, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_class].item()
        
    return pred_class, confidence

def main():
    # --- 1. 設定參數 ---
    model_name = 'mamba_vision_B'  # [cite: 27, 281]
    checkpoint_path = './outputs/mamba_vision_B_best.pth' 
    num_classes = 271 
    img_size = 224 # 論文標準解析度 [cite: 154, 272]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- 2. 建立模型與載入權重 ---
    print(f"==> 建立模型: {model_name}")
    model = create_model(model_name, pretrained=False, num_classes=num_classes)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()

    # 計算模型效能數據 
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"模型參數量: {total_params:.2f} M")
    
    if has_fvcore:
        dummy_input = torch.randn(1, 3, img_size, img_size).to(device)
        flops = FlopCountAnalysis(model, dummy_input).total() / 1e9
        print(f"模型 FLOPs: {flops:.2f} G")

    # 配置圖片轉換 (Transform) [cite: 154]
    config = resolve_data_config({}, model=model)
    transform = create_transform(**config)

    # --- 3. 測試單張圖片 ---
    test_img = "C:/Users/msp/MambaVision/mambavision/test_leaf.jpg" # <--- 改成你的圖片路徑
    if os.path.exists(test_img):
        pred, conf = run_inference(test_img, model, transform, device)
        print(f"\n[單張預測結果]")
        print(f"圖片: {test_img}")
        print(f"預測類別代碼: {pred}")
        print(f"信心度: {conf*100:.2f}%")
    else:
        print(f"\n找不到圖片: {test_img}，跳過單張預測。")

    # --- 4. 驗證整組數據並計算 ACC/F1 [cite: 313] ---
    # 這裡我們用你的 test.txt 來模擬
    test_list = './split/test.txt' 
    if os.path.exists(test_list):
        all_preds = []
        all_targets = []
        print(f"\n==> 正在從 {test_list} 進行整組驗證...")
        
        with open(test_list, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                img_p = parts[0] # 路徑
                target = int(parts[-1]) # 標籤
                
                # 這裡假設 img_p 是相對於 data_dir 的路徑
                full_p = os.path.join("./PDD271/Sample", img_p)
                if os.path.exists(full_p):
                    pred, _ = run_inference(full_p, model, transform, device)
                    all_preds.append(pred)
                    all_targets.append(target)
        
        # 計算指標 
        acc = accuracy_score(all_targets, all_preds) * 100
        f1 = f1_score(all_targets, all_preds, average='macro') * 100
        
        print("-" * 30)
        print(f"最終驗證結果 (Total: {len(all_targets)} 張)")
        print(f"Accuracy (ACC): {acc:.2f}%")
        print(f"Macro F1-Score: {f1:.2f}%")
        print("-" * 30)

if __name__ == '__main__':
    main()