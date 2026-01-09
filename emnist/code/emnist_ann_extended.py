"""
emnist 데이터셋 메인 학습 파일
"""

import pandas as pd
import sys, os
sys.path.append(os.pardir)
import matplotlib.pyplot as plt 
import numpy as np
import fncs as fncs
from multi_layer_net_extended import MultiLayerNetExtended
import optimizer as opt
import time

start = time.time()

# 데이터 불러오기
balanced_test_pathname = "/data/home/kseorang/deeplearning_basic/emnist/archive/emnist-balanced-test.csv"
balanced_train_pathname = "/data/home/kseorang/deeplearning_basic/emnist/archive/emnist-balanced-train.csv"
balanced_test_data = pd.read_csv(balanced_test_pathname)
balanced_train_data = pd.read_csv(balanced_train_pathname)

# 훈련 데이터, 학습 데이터 설정
x_train = np.array(balanced_train_data.iloc[:,1:].values)
t_train = np.array(balanced_train_data.iloc[:,0].values)
x_test = np.array(balanced_test_data.iloc[:,1:].values)
t_test = np.array(balanced_test_data.iloc[:,0].values)

# 이미지 확인
# import matplotlib.pyplot as plt 
# fig,axes = plt.subplots(3,5,figsize=(10,8))
# for i,ax in enumerate(axes.flat):
#     ax.imshow(x_test[i].reshape([28,28]))
# plt.show()

# normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# 과적합을 만들기 위해 데이터 개수를 줄임
x_train = x_train[:300]
t_train = t_train[:300]

max_epochs = 201
train_size = x_train.shape[0]

batch_size = 128
input_size = 784 
hidden_size_list = [100, 100, 100, 100, 100]
output_size = 47

iters_num = 10000 
learning_rate = 0.1
weight_decay_lambda = 0


# 네트워크 생성
network = MultiLayerNetExtended(input_size=input_size, hidden_size_list=hidden_size_list, output_size=output_size, 
                        activation='relu', weight_init_std='relu', weight_decay_lambda=weight_decay_lambda, use_batchnorm=False,
                        use_dropout=True, dropout_ratio=0.3)

# optimizer 설정
optimizer = opt.SGD(lr=learning_rate)

train_loss_list = []
train_acc_list = []
test_acc_list = []

iter_per_epoch = int(max(train_size / batch_size, 1))

epoch_cnt = 0

for i in range(iters_num):
    # 미니배치 획득
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    grads = network.gradient(x_batch, t_batch)
    optimizer.update(network.params, grads)

    if i % iter_per_epoch == 0:
        train_acc = network.accuracy(x_train, t_train)
        test_acc = network.accuracy(x_test, t_test)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)
        
        print("epoch:" + str(epoch_cnt) + ", train acc:" + str(train_acc) + ", test acc:" + str(test_acc))

        max_train_acc = max(train_acc_list)
        max_test_acc = max(test_acc_list)

        epoch_cnt += 1
        if epoch_cnt >= max_epochs:
            break

# 그래프 그리기
markers = {'train': 'o', 'test': 's'}
x = np.arange(len(train_acc_list))
plt.plot(x, train_acc_list, label='train acc')
plt.plot(x, test_acc_list, label='test acc', linestyle='--')
plt.xlabel("epochs")
plt.ylabel("accuracy")
plt.ylim(0, 1.0)
plt.legend(loc='lower right')
plt.text(130, 0.9, 'max_train_acc: ' + str(round(max_train_acc, 2)))
plt.text(130, 0.7, 'max_test_acc: ' + str(round(max_test_acc, 2)))
plt.text(0.5, 0.9, 'Working time: ' +  str(round((time.time() - start), 3)) + "s")
plt.show()

