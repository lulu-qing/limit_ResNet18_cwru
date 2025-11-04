from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import torch
import numpy as np
# x_train,x_test,y_train,y_test = train_test_split(data,label,test_size=0.3,shuffle=True)
class CWRU_dataset(Dataset):
    def __init__(self, root, train=True, index=None, base_sess=None,):
        if train:
            data = np.load(root + "/" + "train_data_0Hcwru_1_2048.npy")
            label = np.load(root + "/" + "train_label_0Hcwru_1_2048.npy")
        else:
            data = np.load(root + "/" + "test_data_0Hcwru_1_2048.npy")
            label = np.load(root + "/" + "test_label_0Hcwru_1_2048.npy")
            
        # 转换为Tensor并增加通道维度 (N, 2048) -> (N, 1, 2048)
        self.data = torch.tensor(data, dtype=torch.float).unsqueeze(1)  # 关键修改
        self.targets = torch.tensor(label, dtype=torch.long)


        if base_sess:
            self.data, self.targets = self.SelectfromDefault(self.data, self.targets, index)

        else:  # new Class session
            if train:
                self.data, self.targets = self.NewClassSelector(self.data, self.targets, index)
            else:
                self.data, self.targets = self.SelectfromDefault(self.data, self.targets, index)

    def __getitem__(self,index):
        return self.data[index], self.targets[index]
    
    def __len__(self):
        return len(self.data)
    
    def SelectfromDefault(self, data, targets, index):
            data_tmp = []
            targets_tmp = []
            for i in index:
                ind_cl = np.where(i == targets)[0]
                if data_tmp == []:
                    data_tmp = data[ind_cl]
                    targets_tmp = targets[ind_cl]
                else:
                    data_tmp = np.vstack((data_tmp, data[ind_cl]))
                    targets_tmp = np.hstack((targets_tmp, targets[ind_cl]))

            return data_tmp, targets_tmp
    
    def NewClassSelector(self, data, targets, index):
            data_tmp = []
            targets_tmp = []
            ind_list = [int(i) for i in index]
            ind_np = np.array(ind_list)
            index = ind_np.reshape((1,5))
            for i in index:
                ind_cl = i
                if data_tmp == []:
                    data_tmp = data[ind_cl]
                    targets_tmp = targets[ind_cl]
                else:
                    data_tmp = np.vstack((data_tmp, data[ind_cl]))
                    targets_tmp = np.hstack((targets_tmp, targets[ind_cl]))

            return data_tmp, targets_tmp
    
# class_index = np.arange(4)
# path = "./data"
# trainset = CWRU_dataset(root=path, train=True, index=class_index, base_sess=True)
