from DataLoader.loader_utils import *
import torch
import os
from torch.utils.data import Dataset
import SimpleITK as sitk
from torch.utils.data.dataloader import DataLoader


class NSCLCDataset(Dataset):
    def __init__(self, root_dir='./data', mode='train'):
        self.root_dir = root_dir
        self.mode = mode
        self.file_names = os.listdir(os.path.join(root_dir, self.mode))

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        if self.file_names[idx][0]=='A' or self.file_names[idx][0]=='G':
            is_bbox = 1
        elif (self.file_names[idx][0]=='L' and self.file_names[idx][4]=='1') or self.file_names[idx][0]=='R':
            is_bbox = 0
        else:
            is_bbox = 2

        img_path = os.path.join(self.root_dir, self.mode,self.file_names[idx], 'ct.nii.gz')
        img_np = sitk.GetArrayFromImage(sitk.ReadImage(img_path))
        img_np = img_np * 2.0 - 1.0
        if is_bbox ==0 or is_bbox ==1:
            mask_path = os.path.join(self.root_dir, self.mode,self.file_names[idx], 'mask.nii.gz')
            mask_np = sitk.GetArrayFromImage(sitk.ReadImage(mask_path))
        else:
            mask_np = np.zeros_like(img_np)

        if self.mode == 'train':
            angle_choices = [-30, -20, -10, 10, 20, 30]
            scale_range = (0.8, 1.2)
            img_np, mask_np = augment_3d(img_np, mask_np, angle_choices, scale_range)

        imageout = torch.from_numpy(img_np).unsqueeze(0).float()
        maskout = torch.from_numpy(mask_np).unsqueeze(0).float()

        grade = int(self.file_names[idx].split('_')[-2])
        cls = str(self.file_names[idx].split('_')[-1])

        if cls == 'adc':
            cls = 0
        elif cls == 'scc':
            cls = 1
        else:
            raise (ValueError)

        if grade == 1 or grade == 2:
            grade = 0
        elif grade == 3 or grade == 4:
            grade = 1
        else:
            raise (ValueError)

        return imageout, torch.tensor([grade,cls]), maskout, torch.tensor(is_bbox, dtype=torch.uint8)


if __name__ == '__main__':
    trainset = NSCLCDataset(root_dir="./data",mode='train')
    trainLoader = DataLoader(trainset, batch_size=1, shuffle=True, pin_memory=True, num_workers=8,
                             drop_last=True)

    print(trainset[10][0].shape)
    print(trainset[10][2].shape)
    print(trainset[10][3])
