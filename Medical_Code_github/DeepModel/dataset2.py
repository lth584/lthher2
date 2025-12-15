import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader
import cv2
# 训练阶段：几何 + 颜色
train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=10, border_mode=cv2.BORDER_REFLECT, p=0.7),
    A.ElasticTransform(alpha=1, sigma=50, p=0.3),
    A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
    A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5),
    A.Normalize(mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)),
    ToTensorV2()
], additional_targets={'mask': 'image'})   # mask 与 image 同步几何变换

# 验证阶段：只做 resize + 归一化
val_transform = A.Compose([
    A.Resize(126, 126),
    A.Normalize(mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)),
    ToTensorV2()
], additional_targets={'mask': 'image'})


class MIMDataset(Dataset):
    def __init__(self,
                 image_dir,
                 omics_csv,
                 label_csv_path,
                 transform=None):
        self.image_dir = image_dir
        # label
        self.label_pd = pd.read_excel(label_csv_path,
                                      dtype={'影像号': str}).set_index('影像号')['Her 2']
        # omics
        self.omics_pd = pd.read_csv(omics_csv,
                                    dtype={'case_id': str}).set_index('case_id')
        self.data_list = [x for x in os.listdir(image_dir)  # 过滤非文件夹
                          if os.path.isdir(os.path.join(image_dir, x))]
        self.transform = transform

    def __len__(self):
        return len(self.data_list)

    def _load_gray(self, path):
        """统一加载灰度图 -> float32 [0,1]"""
        img = Image.open(path).convert('L')  # 转灰度
        if img is None:
            raise FileNotFoundError(path)
        img = img.resize((126, 126))
        img = np.array(img).astype(np.float32) / 255.0
        return img

    def __getitem__(self, idx):
        case_id = self.data_list[idx]
        root = os.path.join(self.image_dir, case_id)

        # 1) 三通道图像
        a = self._load_gray(os.path.join(root, 'A.png'))
        d = self._load_gray(os.path.join(root, 'D.png'))
        v = self._load_gray(os.path.join(root, 'V.png'))
        image = np.stack([a, d, v], axis=-1)        # [H, W, 3]

        # 2) mask
        mask = self._load_gray(os.path.join(root, 'MASK.png'))  # [H, W]

        # 3) 标签 & omics
        label = np.array(self.label_pd.loc[case_id], dtype=np.int64)
        omics = np.array(self.omics_pd.loc[case_id].values, dtype=np.float32)

        # 4) 增强
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']        # Tensor [3,H,W]
            mask  = transformed['mask']         # Tensor [1,H,W]
            mask = (mask > 0.5).float()
        data = {
            'image': image,
            'mask':  mask,         # 保留通道维
            'omics': torch.from_numpy(omics),
            'label': torch.tensor(label),
            'case_id': case_id
        }
        return data

if __name__ == '__main__':
    INPUT_DIR = r"F:\李天会\Her2new\本院2"
    exl_path = r'F:\李天会\Her2new\Omics60\train.csv'
    label_excel = r'F:\李天会\Her2new\本院.xlsx'
    train_ds = MIMDataset(INPUT_DIR, exl_path,label_excel,transform=train_transform)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True,  num_workers=4, pin_memory=True)
    # val_loader  = DataLoader(val_ds,   batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

    for epoch in range(3):
        print(f"Epoch {epoch + 1}")
        for batch_idx, data in enumerate(train_loader):
            print(f"Batch {batch_idx}: Inputs shape={data['mask'].shape}, shape={data['image'].shape}, Labels={data['label']}, id = {data['case_id']}")
        print("-" * 30)