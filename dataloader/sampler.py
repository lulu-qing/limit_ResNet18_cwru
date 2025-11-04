import torch
import numpy as np
import copy
import torch
from torch.utils.data import Dataset, DataLoader
# 实现了一种按照指定类别数量、每个类别内样本数量以及批次数量，从给定的有类别标签的数据集中进行分层采样的功能
# 每次采样时具体抽到哪些类别是不确定的，具有随机性。
class CategoriesSampler():

    def __init__(self, label, n_batch, n_cls, n_per,  ):
        self.n_batch = n_batch  # the number of iterations in the dataloader
        self.n_cls = n_cls
        self.n_per = n_per
        
       

        label = np.array(label)  # all data label
        self.m_ind = []  # the data index of each class
        for i in range(max(label) + 1):
            ind = np.argwhere(label == i).reshape(-1)  # all data index of this class
            ind = torch.from_numpy(ind)
            self.m_ind.append(ind)

    def __len__(self):
        return self.n_batch

    def __iter__(self):

        for i_batch in range(self.n_batch):
            batch = []
            classes = torch.randperm(len(self.m_ind))[:self.n_cls]  # sample n_cls classes from total classes.
            for c in classes:
                l = self.m_ind[c]  # all data indexs of this class
                pos = torch.randperm(len(l))[:self.n_per]  # sample n_per data index of this class
                batch.append(l[pos])
            batch = torch.stack(batch).t().reshape(-1)
            # .t() transpose,
            # due to it, the label is in the sequence of abcdabcdabcd form after reshape,
            # instead of aaaabbbbccccdddd
            yield batch
            # finally sample n_batch*  n_cls(way)* n_per(shot) instances. per bacth.


# 在采样过程中保留基础类别顺序的分层采样机制，按照给定的批次数量、每次采样的类别数量以及每个类别内的样本数量
# 保持类别原有顺序进行采样
class BasePreserverCategoriesSampler():
    #保base class 顺序
    def __init__(self, label, n_batch, n_cls, n_per, ):
        self.n_batch = n_batch  # the number of iterations in the dataloader
        self.n_cls = n_cls
        self.n_per = n_per

        label = np.array(label)  # all data label
        self.m_ind = []  # the data index of each class
        for i in range(max(label) + 1):
            ind = np.argwhere(label == i).reshape(-1)  # all data index of this class
            ind = torch.from_numpy(ind)
            self.m_ind.append(ind)

    def __len__(self):
        return self.n_batch

    def __iter__(self):

        for i_batch in range(self.n_batch):
            batch = []
            #classes = torch.randperm(len(self.m_ind))[:self.n_cls]  # sample n_cls classes from total classes.
            classes=torch.arange(len(self.m_ind))
            for c in classes:
                l = self.m_ind[c]  # all data indexs of this class
                pos = torch.randperm(len(l))[:self.n_per]  # sample n_per data index of this class
                batch.append(l[pos])
            batch = torch.stack(batch).t().reshape(-1)
            # .t() transpose,
            # due to it, the label is in the sequence of abcdabcdabcd form after reshape,
            # instead of aaaabbbbccccdddd
            yield batch
            # finally sample n_batch*  n_cls(way)* n_per(shot) instances. per bacth.

# 
class NewCategoriesSampler():

    def __init__(self, label, n_batch, n_cls, n_per,):
        self.n_batch = n_batch  # the number of iterations in the dataloader
        self.n_cls = n_cls
        self.n_per = n_per

        label = np.array(label)  # all data label
        self.m_ind = []  # the data index of each class
        for i in range(max(label) + 1):
            ind = np.argwhere(label == i).reshape(-1)  # all data index of this class
            ind = torch.from_numpy(ind)
            self.m_ind.append(ind)
        
        self.classlist=np.arange(np.min(label),np.max(label)+1)
        #print(self.classlist)

    def __len__(self):
        return self.n_batch

    def __iter__(self):
        for i_batch in range(self.n_batch):
            batch = []
            for c in self.classlist:
                l = self.m_ind[c]  # all data indexs of this class
                pos = torch.randperm(len(l))[:self.n_per]  # sample n_per data index of this class
                batch.append(l[pos])
            batch = torch.stack(batch).t().reshape(-1)
            yield batch
           

if __name__ == '__main__':
    # q=np.arange(5,10)
    # print(q)
    # y=torch.tensor([5,6,7,8,9,5,6,7,8,9,5,6,7,8,9,5,5,5,55,])
    # label = np.array(y)  # all data label
    # m_ind = []  # the data index of each class
    # for i in range(max(label) + 1):
    #     ind = np.argwhere(label == i).reshape(-1)  # all data index of this class
    #     ind = torch.from_numpy(ind)
    #     m_ind.append(ind)
    # print(m_ind, len(m_ind))
    # 假设我们有 6 个类别，每个类别有若干个样本
    labels = torch.tensor([0, 0, 1, 1, 3, 3, 4, 4, 5, 5, 2, 2])  # 12 个样本，6 个类别
    # sampler = CategoriesSampler(labels, n_cls=3, n_per=2, n_batch=1)
    # for idx in sampler:
    #     print(idx)  # 输出随机选择的样本索引

    # # 示例：按顺序选择每个类别，从每个类别中选择 2 个样本
    # sampler = BasePreserverCategoriesSampler(labels, n_cls=3, n_per=2, n_batch=1)
    # for idx in sampler:
    #     print(idx)  # 输出按顺序选择的样本索引

    # # 示例：按 classlist 顺序选择类别，从每个类别中选择 2 个样本
    sampler = NewCategoriesSampler(labels,n_batch=1,n_cls=1, n_per=2)
    for idx in sampler:
        print(idx)  # 输出按 classlist 顺序选择的样本索引
    # 示例数据集 (类别标签)
  
