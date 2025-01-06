import pandas as pd
import torch

# CSV 文件路径
csv_file = "../../data/PROMISE/ant-1.6.csv"

# 读取 CSV 文件
df = pd.read_csv(csv_file)
# print(df.head())

# 获取'bug' 和 'name'列的数据
bug_count = df['bug'].values
name = df['name'].values

# 将两列数据一一对应地组合成一个列表的元组
bug_name_dict = dict(zip(name, bug_count))

AntClassLoader_bug = bug_name_dict.get('org.apache.tools.ant.AntClassLoader', None)
print(AntClassLoader_bug)

# 把bug标签添加到图节点特征中
G = torch.load("../graph_data/AntClassLoader0.pt")

bug_tensor = torch.tensor([AntClassLoader_bug] * G.x.size(0), dtype=torch.float32).view(-1, 1)

G.x = torch.cat((G.x, bug_tensor), dim=1)
print(G)
print(G.x)
torch.save(G, "../graph_data/AntClassLoader0.pt")