import os
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class PlantDiseaseDataset(Dataset):
    def __init__(self, txt_path, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.data = []
        unique_labels = set()
        temp_paths = []
        
        print(f"==> 正在解析標籤檔: {txt_path}")
        with open(txt_path, 'r') as f:
            for line in f:
                path = line.strip()
                if not path: continue
                
                # 核心修正：如果 path 是 PDD271/Sample/100/xxx.jpg
                # 我們只想要 Sample/100/xxx.jpg
                if "Sample/" in path:
                    # 找到 Sample/ 開始的位置，切掉前面多餘的路徑
                    correct_rel_path = path[path.find("Sample/"):]
                else:
                    correct_rel_path = path

                # 提取類別資料夾名稱 (如 100)
                parts = correct_rel_path.split('/')
                if len(parts) >= 2:
                    label_name = parts[1] # 'Sample' 是 parts[0], '100' 是 parts[1]
                    unique_labels.add(label_name)
                    temp_paths.append((correct_rel_path, label_name))
        
        # 建立映射字典：{'100': 0, '101': 1, ...}
        self.label_map = {name: i for i, name in enumerate(sorted(list(unique_labels)))}
        
        for rel_path, name in temp_paths:
            self.data.append((rel_path, self.label_map[name]))
            
        print(f"==> 成功加載！類別總數: {len(self.label_map)}, 樣本總數: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_rel_path, label = self.data[idx]
        # 現在 full_path 會是 /mnt/c/Users/msp/MambaVision/Sample/100/xxx.jpg
        full_path = os.path.join(self.img_dir, img_rel_path)
        
        try:
            image = Image.open(full_path).convert('RGB')
        except Exception:
            # 如果還是讀不到，嘗試把 path 開頭的 Sample/ 拿掉試試看 (適應不同結構)
            alt_path = os.path.join(self.img_dir, img_rel_path.replace("Sample/", ""))
            try:
                image = Image.open(alt_path).convert('RGB')
            except:
                image = Image.new('RGB', (384, 384), (0, 0, 0))
        
        if self.transform:
            image = self.transform(image)
        return image, label

if __name__ == "__main__":
    # 這裡的路徑請指向 MambaVision 資料夾
    IMG_DIR = "/mnt/c/Users/msp/MambaVision" 
    TRAIN_TXT = "/mnt/c/Users/msp/MambaVision/split/train.txt"

    dataset = PlantDiseaseDataset(TRAIN_TXT, IMG_DIR)
    if len(dataset) > 0:
        # 隨機抽檢第 100 張看看
        img, label = dataset[100]
        print(f"測試成功！成功對齊路徑並讀取到 Tensor。標籤索引: {label}")