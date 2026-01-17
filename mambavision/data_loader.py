import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os

class PDDDataset(Dataset):
    def __init__(self, txt_path, transform=None):
        # 讀取 txt 裡的所有圖片路徑
        with open(txt_path, 'r') as f:
            self.img_paths = [line.strip() for line in f.readlines() if line.strip()]
        
        self.transform = transform
        
        # 自動建立類別映射：例如 '100' -> 0, '101' -> 1
        # 我們從路徑中提取資料夾名稱 (PDD271/Sample/100/xxx.JPG -> 100)
        all_folders = [p.split('/')[-2] for p in self.img_paths]
        self.classes = sorted(list(set(all_folders)))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        print(f"成功加載 {len(self.img_paths)} 張圖片，偵測到 {len(self.classes)} 個類別。")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        # 讀取圖片
        image = Image.open(img_path).convert('RGB')
        
        # 從路徑獲取標籤
        folder_name = img_path.split('/')[-2]
        label = self.class_to_idx[folder_name]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def get_custom_data_loaders(image_root, train_list, val_list, batch_size=16, num_workers=4):
    # 定義圖片預處理 (MambaVision 預設輸入 224x224)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = PDDDataset(train_list, transform=transform)
    val_dataset = PDDDataset(val_list, transform=transform)

    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,  # 訓練時打散圖片
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, # 驗證時不需打散
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, train_dataset.nb_classes if hasattr(train_dataset, 'nb_classes') else len(train_dataset.classes)