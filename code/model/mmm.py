import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import DataLoader

class HeteroGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(HeteroGCN, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        # 第一层卷积 + 激活函数
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        
        # 第二层卷积（输出层）
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)
    

# 加载数据
data = torch.load("../preprocess/graph_data.pt")  # 你构建的图数据
data.y = node_labels  # 添加标签