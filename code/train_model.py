from tqdm import tqdm


# 模型设置(后续改成参数的形式)
batch_size = 16
num_epochs = 10

lr = 0.001


def train_model():
    model = model.cuda()

    for epoch in tqdm(range(num_epochs)):
        model.train()
        
