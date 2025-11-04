# import argparse

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from models.resnet18_encoder import *
# from models.resnet20_cifar import *


# class MYNET(nn.Module):

#     def __init__(self, args, mode=None):
#         super().__init__()

#         self.mode = mode
#         self.args = args
#         self.num_features = 64
#         if self.args.dataset in ['cifar100']:
#             self.encoder = resnet20()
#         self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
#         self.fc = nn.Linear(self.num_features, self.args.num_classes, bias=False)

#     def forward_metric(self, x):
#         x = self.encode(x)
#         if 'cos' in self.mode:
#             x = F.linear(F.normalize(x, p=2, dim=-1), F.normalize(self.fc.weight, p=2, dim=-1))
#             x = self.args.temperature * x

#         elif 'dot' in self.mode:
#             x = self.fc(x)
#             x = self.args.temperature * x
#         return x

#     def encode(self, x):
#         x = self.encoder(x)
#         x = F.adaptive_avg_pool2d(x, 1)
#         x = x.squeeze(-1).squeeze(-1)
#         return x

#     def forward(self, input):
#         if self.mode != 'encoder':
#             input = self.forward_metric(input)
#             return input
#         elif self.mode == 'encoder':
#             input = self.encode(input)
#             return input
#         else:
#             raise ValueError('Unknown mode')

#     def update_fc(self,dataloader,class_list,session):
#         for batch in dataloader:
#             data, label = [_.cuda() for _ in batch]
#             data=self.encode(data).detach()

#         if self.args.not_data_init:
#             new_fc = nn.Parameter(
#                 torch.rand(len(class_list), self.num_features, device="cuda"),
#                 requires_grad=True)
#             nn.init.kaiming_uniform_(new_fc, a=math.sqrt(5))
#         else:
#             new_fc = self.update_fc_avg(data, label, class_list)

#         if 'ft' in self.args.new_mode:  # further finetune
#             self.update_fc_ft(new_fc,data,label,session)

#     def update_fc_avg(self,data,label,class_list):
#         new_fc=[]
#         for class_index in class_list:
#             #print(class_index)
#             data_index=(label==class_index).nonzero().squeeze(-1)
#             embedding=data[data_index]
#             proto=embedding.mean(0)
#             new_fc.append(proto)
#             self.fc.weight.data[class_index]=proto
#             #print(proto)
#         new_fc=torch.stack(new_fc,dim=0)
#         return new_fc

#     def get_logits(self,x,fc):
#         if 'dot' in self.args.new_mode:
#             return F.linear(x,fc)
#         elif 'cos' in self.args.new_mode:
#             return self.args.temperature * F.linear(F.normalize(x, p=2, dim=-1), F.normalize(fc, p=2, dim=-1))

#     def update_fc_ft(self,new_fc,data,label,session):
#         new_fc=new_fc.clone().detach()
#         new_fc.requires_grad=True
#         optimized_parameters = [{'params': new_fc}]
#         optimizer = torch.optim.SGD(optimized_parameters,lr=self.args.lr_new, momentum=0.9, dampening=0.9, weight_decay=0)

#         with torch.enable_grad():
#             for epoch in range(self.args.epochs_new):
#                 old_fc = self.fc.weight[:self.args.base_class + self.args.way * (session - 1), :].detach()
#                 fc = torch.cat([old_fc, new_fc], dim=0)
#                 logits = self.get_logits(data,fc)
#                 loss = F.cross_entropy(logits, label)
#                 optimizer.zero_grad()
#                 loss.backward()
#                 optimizer.step()
#                 pass

#         self.fc.weight.data[self.args.base_class + self.args.way * (session - 1):self.args.base_class + self.args.way * session, :].copy_(new_fc.data)

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.resnet18_encoder import  ResNet18_1D
from models.resnet20_cifar import *
from models.refconv import RepConv1D, RepConvBlock1D  # 假设RepConv1D实现在refconv.py中


class CNNModel(nn.Module):

    def __init__(self):
        super(CNNModel, self).__init__()

        self.feature = nn.Sequential()
        self.feature.add_module('f_conv1', nn.Conv1d(1, 32, kernel_size=64, stride=16, padding=24))
        self.feature.add_module('f_bn1', nn.BatchNorm1d(32))
        self.feature.add_module('f_relu1', nn.ReLU())
        self.feature.add_module('f_pool1', nn.MaxPool1d(2, 2))

        self.feature.add_module('f_conv2', nn.Conv1d(32, 64, kernel_size=3, stride=1, padding='same'))
        self.feature.add_module('f_bn2', nn.BatchNorm1d(64))
        self.feature.add_module('f_relu2', nn.ReLU())
        self.feature.add_module('f_pool2', nn.MaxPool1d(2, 2))

        self.feature.add_module('f_conv3', nn.Conv1d(64, 128, kernel_size=3, stride=1, padding='same'))
        self.feature.add_module('f_bn3', nn.BatchNorm1d(128))
        self.feature.add_module('f_relu3', nn.ReLU())
        self.feature.add_module('f_pool3', nn.MaxPool1d(2, 2))

        self.feature.add_module('f_conv4', nn.Conv1d(128, 256, kernel_size=3, stride=1, padding='same'))
        self.feature.add_module('f_bn4', nn.BatchNorm1d(256))
        self.feature.add_module('f_relu4', nn.ReLU())
        self.feature.add_module('f_pool4', nn.MaxPool1d(2, 2))

        self.feature.add_module('f_conv5', nn.Conv1d(256, 512, kernel_size=3, stride=1, padding='same'))
        self.feature.add_module('f_bn5', nn.BatchNorm1d(512))
        self.feature.add_module('f_relu5', nn.ReLU())
        self.feature.add_module('f_pool5', nn.MaxPool1d(2, 2))
        # self.feature.add_module('f_flatten', nn.Flatten())


    def forward(self, input_data):
        
        feature = self.feature(input_data)      
#         feature = feature.view(-1, 512 * 4)

        return feature



###############################################
# class MYNET(nn.Module):

#     def __init__(self, args, mode=None):
#         super().__init__()

#         self.mode = mode
#         self.args = args
#         self.num_features = 512
#         if self.args.dataset in ['cwru']:
#             self.encoder = ResNet18_1D()
#         self.avgpool = nn.Identity() 
#         self.fc = nn.Linear(self.num_features, self.args.num_classes, bias=False)

#     def forward_metric(self, x):
#         x = self.encode(x)
#         if 'cos' in self.mode:
#             x = F.linear(F.normalize(x, p=2, dim=-1), F.normalize(self.fc.weight, p=2, dim=-1))
#             x = self.args.temperature * x

#         elif 'dot' in self.mode:
#             x = self.fc(x)
#             x = self.args.temperature * x
#         return x

#     # def encode(self, x):
#     #     x = self.encoder(x)
        
#     #     x = F.adaptive_avg_pool1d(x, 1)
#     #     x = x.squeeze(-1).squeeze(-1)
#     #     return x
#     def encode(self, x):
                   
#         return self.encoder(x)  # 直接返回ResNet18_1D的输出

#     def forward(self, input):
#         if self.mode != 'encoder':
#             input = self.forward_metric(input)
#             return input
#         elif self.mode == 'encoder':
#             input = self.encode(input)
#             return input
#         else:
#             raise ValueError('Unknown mode')

#     def update_fc(self,dataloader,class_list,session):
#         for batch in dataloader:
#             data, label = [_.cuda() for _ in batch]
#             data=self.encode(data).detach()

#         if self.args.not_data_init:
          
#             new_fc = nn.Parameter(
#                 torch.rand(len(class_list), self.num_features, device="cuda"),
#                 requires_grad=True)
#             nn.init.kaiming_uniform_(new_fc, a=math.sqrt(5))
            
#         else:
    
#             new_fc = self.update_fc_avg(data, label, class_list)
            

#         if 'ft' in self.args.new_mode:  # further finetune
#             self.update_fc_ft(new_fc,data,label,session)

#     def update_fc_avg(self,data,label,class_list):
#         new_fc=[]
        
#         for class_index in class_list:
#             #print(class_index)
#             data_index=(label==class_index).nonzero().squeeze(-1)
#             embedding=data[data_index]
#             # print(embedding.shape)
#             proto=embedding.mean(0)
#             # print(proto.shape)
#             new_fc.append(proto)
#             self.fc.weight.data[class_index]=proto
        
#         new_fc=torch.stack(new_fc,dim=0)
#         return new_fc

#     def get_logits(self,x,fc):
#         if 'dot' in self.args.new_mode:
      
#             return F.linear(x,fc)
#         elif 'cos' in self.args.new_mode:
            
#             return self.args.temperature * F.linear(F.normalize(x, p=2, dim=-1), F.normalize(fc, p=2, dim=-1))

#     def update_fc_ft(self,new_fc,data,label,session):
#         new_fc=new_fc.clone().detach()
#         new_fc.requires_grad=True
#         optimized_parameters = [{'params': new_fc}]
#         optimizer = torch.optim.SGD(optimized_parameters,lr=self.args.lr_new, momentum=0.9, dampening=0.9, weight_decay=0)

#         with torch.enable_grad():
#             for epoch in range(self.args.epochs_new):
#                 old_fc = self.fc.weight[:self.args.base_class + self.args.way * (session - 1), :].detach()
#                 fc = torch.cat([old_fc, new_fc], dim=0)
#                 logits = self.get_logits(data,fc)
                
#                 loss = F.cross_entropy(logits, label)
#                 optimizer.zero_grad()
#                 loss.backward()
#                 optimizer.step()
#                 pass

#         self.fc.weight.data[self.args.base_class + self.args.way * (session - 1):self.args.base_class + self.args.way * session, :].copy_(new_fc.data)



######################################
class MYNET(nn.Module):

    def __init__(self, args, mode=None, use_repconv=False):
        super().__init__()

        self.mode = mode
        self.args = args
        self.num_features = 512
        self.use_repconv = use_repconv  # 控制是否使用RepConv1D
        if self.args.dataset in ['cwru']:
            if self.use_repconv:
                self.encoder = self._build_repconv_encoder()  # 使用RepConv1D
            else:
                self.encoder = ResNet18_1D()  # 默认ResNet18_1D
        self.avgpool = nn.Identity() 
        self.fc = nn.Linear(self.num_features, self.args.num_classes, bias=False)
    
    
    def _build_repconv_encoder(self):
        """构建RepConv1D版的Encoder"""
        return nn.Sequential(
            RepConvBlock1D(1, 64, stride=2),  # 替代ResNet的初始卷积层
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
            self._make_repconv_layer(64, 64, 2),
            self._make_repconv_layer(64, 128, 2, stride=2),
            self._make_repconv_layer(128, 256, 2, stride=2),
            self._make_repconv_layer(256, 512, 2, stride=2),
            nn.AdaptiveAvgPool1d(1)
        )
    
    
    def _make_repconv_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = []
        layers.append(RepConvBlock1D(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(RepConvBlock1D(out_channels, out_channels))
        return nn.Sequential(*layers)   
    
  

    def forward_metric(self, x):
        x = self.encode(x)
        if 'cos' in self.mode:
            x = F.linear(F.normalize(x, p=2, dim=-1), F.normalize(self.fc.weight, p=2, dim=-1))
            x = self.args.temperature * x

        elif 'dot' in self.mode:
            x = self.fc(x)
            x = self.args.temperature * x
        return x

    # def encode(self, x):
    #     x = self.encoder(x)
        
    #     x = F.adaptive_avg_pool1d(x, 1)
    #     x = x.squeeze(-1).squeeze(-1)
    #     return x
    def encode(self, x):
        if x.dim() == 4:  # 处理可能的[B,1,1,L]输入
            x = x.squeeze(1)
        x = self.encoder(x)
        if isinstance(x, tuple):  # 如果RepConv1D返回多值
            x = x[0]
        return x.squeeze(-1) if x.dim() > 2 else x  # 确保输出为[B, D]


    def forward(self, input):
        if self.mode != 'encoder':
            input = self.forward_metric(input)
            return input
        elif self.mode == 'encoder':
            input = self.encode(input)
            return input
        else:
            raise ValueError('Unknown mode')

    def update_fc(self,dataloader,class_list,session):
        for batch in dataloader:
            data, label = [_.cuda() for _ in batch]
            data=self.encode(data).detach()

        if self.args.not_data_init:
          
            new_fc = nn.Parameter(
                torch.rand(len(class_list), self.num_features, device="cuda"),
                requires_grad=True)
            nn.init.kaiming_uniform_(new_fc, a=math.sqrt(5))
            
        else:
    
            new_fc = self.update_fc_avg(data, label, class_list)
            

        if 'ft' in self.args.new_mode:  # further finetune
            self.update_fc_ft(new_fc,data,label,session)

    def update_fc_avg(self,data,label,class_list):
        new_fc=[]
        
        for class_index in class_list:
            #print(class_index)
            data_index=(label==class_index).nonzero().squeeze(-1)
            embedding=data[data_index]
            # print(embedding.shape)
            proto=embedding.mean(0)
            # print(proto.shape)
            new_fc.append(proto)
            self.fc.weight.data[class_index]=proto
        
        new_fc=torch.stack(new_fc,dim=0)
        return new_fc

    def get_logits(self,x,fc):
        if 'dot' in self.args.new_mode:
      
            return F.linear(x,fc)
        elif 'cos' in self.args.new_mode:
            
            return self.args.temperature * F.linear(F.normalize(x, p=2, dim=-1), F.normalize(fc, p=2, dim=-1))

    def update_fc_ft(self,new_fc,data,label,session):
        new_fc=new_fc.clone().detach()
        new_fc.requires_grad=True
        optimized_parameters = [{'params': new_fc}]
        optimizer = torch.optim.SGD(optimized_parameters,lr=self.args.lr_new, momentum=0.9, dampening=0.9, weight_decay=0)

        with torch.enable_grad():
            for epoch in range(self.args.epochs_new):
                old_fc = self.fc.weight[:self.args.base_class + self.args.way * (session - 1), :].detach()
                fc = torch.cat([old_fc, new_fc], dim=0)
                logits = self.get_logits(data,fc)
                
                loss = F.cross_entropy(logits, label)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                pass

        self.fc.weight.data[self.args.base_class + self.args.way * (session - 1):self.args.base_class + self.args.way * session, :].copy_(new_fc.data)
##############################





import torch
from torchsummary import summary
if __name__ == '__main__':
    x = torch.randn(size=(1,1,1024))
    # x = torch.randn(size=(1,64,224))
    # model = Bottlrneck(64,64,256,True)
    model = MYNET(args, mode=args.base_mode)
    # model = resnet20()
    # model = CNNModel()
    output = model(x)
    print(f'输入尺寸为:{x.shape}')
    print(f'输出尺寸为:{output.shape}')
    # print(model)
    summary(model,(1,1024), device='cpu')