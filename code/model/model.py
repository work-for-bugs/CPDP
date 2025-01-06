import torch
import torch.nn as nn
from torch.nn import Linear, MultiheadAttention
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import torch.optim as optim
from torch_geometric.data import Data, DataLoader

class CrossAttentionGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_edge_types):
        super(CrossAttentionGCN, self).__init__()
        self.gcn1 = CrossAttentionGCNLayer(in_channels, hidden_channels, num_edge_types)
        self.gcn2 = CrossAttentionGCNLayer(hidden_channels, out_channels, num_edge_types)
        self.fc_out = nn.Linear(out_channels, 1)  # 用于最终分类或回归
    

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        
        # 分离节点特征和标签
        node_features, labels = x[:, :-1], x[:, -1:]  # [num_nodes, feature_dim], [num_nodes, 1]

        # 图卷积
        x = self.gcn1(node_features, edge_index, edge_attr)
        x = torch.relu(x)
        x = self.gcn2(x, edge_index, edge_attr)

        # 分类或回归任务
        out = self.fc_out(x)  # [num_nodes, 1]
        return out, labels  # 返回预测结果和真实标签
    

    
# 注意力模块
class CrossAttentionGCNLayer(MessagePassing):
    def __init__(self, in_channels, out_channels, num_edge_types):
        super(CrossAttentionGCNLayer, self).__init__(aggr="add")  # 聚合方式为加和
        self.linear = nn.Linear(in_channels, out_channels) # 节点特征线性变换
        self.edge_type_embed = nn.Embedding(num_edge_types, in_channels) # 边类型嵌入
        self.attention = nn.Linear(in_channels + in_channels, 1)    # 注意力权重计算
        self.out_channels = out_channels

    def forward(self, x, edge_index, edge_attr):
        # x: 节点特征 [num_nodes, feature_dim]
        # edge_index: 边索引 [2, num_edges]
        # edge_attr: 边特征 [num_edges, edge_dim+1]

        # 分离边特征中的边类型 (最后一列为边类型)
        edge_type = edge_attr[:, -1].long()  # [num_edges]
        edge_features = edge_attr[:, :-1]  # [num_edges, edge_dim]
        
        # 对边类型进行嵌入
        edge_type_emb = self.edge_type_embed(edge_type)  # [num_edges, in_channels]

        # 计算交叉注意力权重
        edge_context = torch.cat([edge_features, edge_type_emb], dim=1)  # [num_edges, edge_dim + in_channels]
        
        attention_weights = self.attention(edge_context).squeeze(-1)  # [num_edges]
        
        attention_weights = softmax(attention_weights, edge_index[0])  # 归一化注意力权重  [num_edges]
        
        

        # 图卷积
        out = self.propagate(edge_index, x=x, edge_attr=edge_features, edge_weight=attention_weights)
        return out
    
    def message(self, x_j, edge_attr, edge_weight):
        # 线性变换确保维度匹配
        return edge_weight.view(-1, 1) * self.linear(x_j)

from torch_geometric.data import Data

# 图数据
data = torch.load("../graph_data/AntClassLoader0.pt")
print(data)

# 创建模型
num_edge_types = 3  # 几种边类型
model = CrossAttentionGCN(in_channels=768, hidden_channels=128, out_channels=64, num_edge_types=num_edge_types)

# 模型前向传播
output, labels = model(data)


# 打印结果
print("输出形状:", output.shape)
print("标签形状:", labels.shape)


