from utils import *
from tqdm import tqdm
import torch.nn.functional as F

def replace_base_fc(trainset, model, args):
    # replace fc.weight with the embedding average of train data
    model = model.eval()

    trainloader = torch.utils.data.DataLoader(
        dataset=trainset, 
        batch_size=128,
        num_workers=args.num_workers, 
        pin_memory=True, 
        shuffle=False
    )

    embedding_list = []
    label_list = []
    
    with torch.no_grad():
        for i, batch in enumerate(trainloader):
            data, label = [_.cuda() for _ in batch]
            
            # 解决维度问题：将 [B, 1, 1, 2048] 转为 [B, 1, 2048]
            if data.dim() == 4:
                data = data.squeeze(1)  # 从 [B,1,1,2048] -> [B,1,2048]
            elif data.dim() == 2:
                data = data.unsqueeze(1)  # 从 [B,2048] -> [B,1,2048]
            
            # 解决DataParallel访问问题
            model.module.mode = 'encoder'
            embedding = model.module.encode(data)  # 使用module访问底层模型

            embedding_list.append(embedding.cpu())
            label_list.append(label.cpu())
    
    embedding_list = torch.cat(embedding_list, dim=0)
    label_list = torch.cat(label_list, dim=0)

    proto_list = []
    for class_index in range(args.base_class):
        data_index = (label_list == class_index).nonzero()
        embedding_this = embedding_list[data_index.squeeze(-1)]
        embedding_this = embedding_this.mean(0)
        proto_list.append(embedding_this)

    proto_list = torch.stack(proto_list, dim=0)
    model.module.fc.weight.data[:args.base_class] = proto_list

    return model