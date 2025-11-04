# %%
from scipy.io import loadmat
import numpy as np
import os
from skimage.transform import resize
from sklearn.preprocessing import MinMaxScaler



# 数据参数配置
WINDOW_SIZE = 2048
STEP_SIZE = 128
TARGET_HEIGHT = 224  # ResNet标准输入高度
TARGET_WIDTH = 224   # ResNet标准输入宽度

def convert_to_2d(signal_1d):
    """将1D信号转换为2D图像格式"""
    # 归一化到[0,1]
    scaler = MinMaxScaler()
    signal_1d = scaler.fit_transform(signal_1d)
    
    # 转换为频谱图 (这里简化为直接reshape，实际可以使用STFT等时频转换)
    signal_2d = signal_1d.reshape(32, 64)  # 32x64 = 2048
    
    # 插值到ResNet输入尺寸
    signal_2d = resize(signal_2d, (TARGET_HEIGHT, TARGET_WIDTH), 
                      anti_aliasing=True)
    
    # 复制为3通道(RGB)
    signal_2d = np.stack([signal_2d]*3, axis=-1)
    return signal_2d

def sliding_window(arr, window_size, step_size):
    """滑动窗口切分数据并转换为2D图像"""
    output = []
    for i in range(0, arr.shape[0] - window_size + 1, step_size):
        window = arr[i:i+window_size, :]
        # 转换为2D图像
        window_2d = convert_to_2d(window)
        output.append(window_2d)
    return np.array(output)



file_names = os.listdir('E:\\数据集\\CWRU\\0HP')
print(file_names)
data_dict = []
for file_name in file_names:
    file_path = os.path.join('E:\\数据集\\CWRU\\0HP',file_name)
    file = loadmat(file_path)
    data=[]
    for key in file.keys():
        if 'DE'in key:
            data_dict.append(file[key])

# %%
print(len(data_dict))
data_dict[0].shape

# # %%
# import matplotlib.pyplot as plt
# # 滑窗窗口大小
# window_size = 2048
# # 滑窗步大小
# step_size = 128

# # data = np.array(data)
# def sliding_window(arr,window_size, step_size):
#     output = []
#     for i in range(0, arr.shape[0] - window_size + 1, step_size):
#         window = arr[i:i+window_size, :]
#         output.append(window)
#     return np.array(output)

# df = []
# # num = 3



# 
# 处理每个文件的数据
processed_data = []
for data in data_dict:
    output = sliding_window(data, WINDOW_SIZE, STEP_SIZE)[:400]  # 限制每个文件400个样本
    processed_data.append(output)

# 合并所有数据
all_data = np.concatenate(processed_data, axis=0)
print(f"处理后数据形状: {all_data.shape}")  # (n_samples, 224, 224, 3)

# 创建标签
n = len(all_data) // 10
labels = np.concatenate([np.full(n, i) for i in range(10)])

# 划分训练测试集
train_data, train_labels = [], []
test_data, test_labels = [], []

for class_label in range(10):
    class_indices = np.where(labels == class_label)[0]
    
    # 训练集: 前300个样本
    train_indices = class_indices[:300]
    train_data.append(all_data[train_indices])
    train_labels.append(labels[train_indices])
    
    # 测试集: 剩余样本
    test_indices = class_indices[300:]
    test_data.append(all_data[test_indices])
    test_labels.append(labels[test_indices])

# 合并并保存
train_data = np.concatenate(train_data, axis=0)
train_labels = np.concatenate(train_labels, axis=0)
test_data = np.concatenate(test_data, axis=0)
test_labels = np.concatenate(test_labels, axis=0)

# 调整维度顺序为PyTorch格式 (N, C, H, W)
train_data = np.transpose(train_data, (0, 3, 1, 2))
test_data = np.transpose(test_data, (0, 3, 1, 2))

print(f"训练集形状: {train_data.shape}, 标签形状: {train_labels.shape}")
print(f"测试集形状: {test_data.shape}, 标签形状: {test_labels.shape}")

np.save('train_data_0Hcwru_1_2048.npy', train_data)
np.save('train_label_0Hcwru_1_2048.npy', train_labels)

np.save('test_data_0Hcwru_1_2048.npy', test_data)
np.save('test_label_0Hcwru_1_2048.npy', test_labels)

# %%



