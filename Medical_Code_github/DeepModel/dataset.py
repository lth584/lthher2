import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from torchvision import transforms

class MIMDataset(Dataset):
    def __init__(self, image_dir, Omics_csv, label_csv_path, add_noise=False):
        """
        Args:
            image_dir: 原始图像文件夹路径包含mask
            csv_path: 可选的CSV文件，包含图像和Mask的配对信息（若无则按文件名匹配）
            transform: 原始图像的预处理流程
            mask_transform: Mask的预处理流程
        """
        self.image_dir = image_dir
        pd_label = pd.read_excel(label_csv_path, dtype={'影像号': str}).set_index('影像号')
        self.label_pd =pd_label['Her 2']
        # 通过CSV或文件名配对图像和Mask
        self.data_list = os.listdir(image_dir) ## 记录文件名字
        self.Omics_data = pd.read_csv(Omics_csv,dtype={'case_id': str}).set_index('case_id')
        self.add_noise = add_noise
        self.color_jitter = transforms.ColorJitter(brightness=0.3,contrast=0.3)
        self.random_grayscale = transforms.RandomGrayscale(0.2)
        # self.CLA= A.CLAHE(clip_limit=2.0, tile_grid_size=(8,8), p=0.3)
    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir,self.data_list[idx])
        data={}
        data['label'] = np.array(self.label_pd.loc[self.data_list[idx]])
        data['Omics'] =np.array(self.Omics_data.loc[self.data_list[idx]].values)
        mask_file = img_path+'\MASK.png'
        data['mask'] = self.safe_image_load(mask_file)
        a_file = img_path + '\A.png'
        d_file = img_path + '\D.png'
        v_file = img_path + '\V.png'
        image1 = self.safe_image_load(a_file,is_image=True)
        image2 = self.safe_image_load(d_file,is_image=True)
        image3 = self.safe_image_load(v_file,is_image=True)
        stacked_image = np.stack([image1, image2, image3], axis=-1)
        if self.add_noise:
            stacked_image = self.add_random_noise(stacked_image)
        data['image'] = np.transpose(stacked_image, (2, 0, 1))
        data['mask'] = data['mask'][ np.newaxis,:, :]
        # print(data['label'],self.data_list[idx])
        return data

    def safe_image_load(self, path, default=None, is_image=False):
        """安全加载图像的函数"""
        try:
            img = Image.open(path).convert('L')
            if is_image and self.add_noise:
                img = self.color_jitter(img)
                img = self.random_grayscale(img)
                # img = self.CLA(img)
            if img is None:
                raise ValueError("Image.open返回None")
            else:
                img = img.resize((224, 224))
                img = np.array(img) / 255
            return img  # 统一转换为灰度
        except Exception as e:
            print(f"警告: 无法加载 {path} - {str(e)}")
            return default  # or Image.new('L', (126, 126), color=0)  # 返回空白图像
    def  add_random_noise(self, image,noise_type='gaussian', noise_level=0.1):
        """添加随机噪声到图像"""
        if noise_type == 'gaussian':
            noise = np.random.normal(0, noise_level, image.shape)
            noisy_image = image + noise
            return np.clip(noisy_image, 0, 1)  # 限制在 [0, 1] 范围
        elif noise_type == 'salt_pepper':
            noisy_image = np.copy(image)
            salt_pepper = np.random.rand(*image.shape[:2])
            # 椒噪声 (0)
            noisy_image[salt_pepper < noise_level / 2] = 0
            # 盐噪声 (1)
            noisy_image[salt_pepper > 1 - noise_level / 2] = 1
            return noisy_image
        else:
            raise ValueError(f"未知噪声类型: {noise_type}")

if __name__ == '__main__':

    # 2. 创建 Dataset 和 DataLoader
    INPUT_DIR = r"F:\李天会\Her2new\本院2"
    exl_path = r'F:\李天会\Her2new\Omics60\train.csv'
    label_excel=r'F:\李天会\Her2new\本院.xlsx'
    # INPUT_DIR = r"F:\李天会\Her2new\外院2"
    # exl_path = r'F:\李天会\Her2new\Omics60\test.csv'
    # label_excel = r'F:\李天会\Her2new\省立.xlsx'
    dataset = MIMDataset(INPUT_DIR, exl_path,label_excel,add_noise=True)
    # for i in range(dataset.__len__()):
    #     dataset.__getitem__(i)

    dataloader = DataLoader(
        dataset,
        batch_size=8,       # 每批4个样本
        shuffle=True,       # 打乱数据
        num_workers=2,      # 使用2个子进程加载数据
        pin_memory=True     # 加速GPU传输（如果有GPU）
    )

    # 3. 模拟训练循环
    for epoch in range(3):  # 2个epoch
        print(f"Epoch {epoch + 1}")
        for batch_idx, data in enumerate(dataloader):
            # 这里替换为实际的模型训练逻辑（如 inputs 输入模型，计算损失等）
            print(f"Batch {batch_idx}: Inputs shape={data['mask'].shape}, shape={data['image'].shape},Labels={data['label']}")
        print("-" * 30)