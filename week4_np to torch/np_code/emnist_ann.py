import pandas as pd
import sys, os
sys.path.append(os.pardir)
import matplotlib.pyplot as plt 
import numpy as np
import fncs as fncs
from multi_layer_net import MultiLayerNet
import optimizer as opt

# 데이터 불러오기
balanced_test_pathname = "archive\emnist-balanced-test.csv"
balanced_train_pathname = "archive\emnist-balanced-train.csv"

balanced_test_data = pd.read_csv(balanced_test_pathname)
balanced_train_data = pd.read_csv(balanced_train_pathname)

x_train = np.array(balanced_train_data.iloc[:,1:].values)
t_train = np.array(balanced_train_data.iloc[:,0].values)
x_test = np.array(balanced_test_data.iloc[:,1:].values)
t_test = np.array(balanced_test_data.iloc[:,0].values)

# normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# one-hot-encoding
# t_train = pd.get_dummies(t_train)
# t_test = pd.get_dummies(t_test)
# t_train = t_train.to_numpy()
# t_test= t_test.to_numpy()
# t_train = (t_train).astype('float64')
# t_test= (t_test).astype('float64')

train_size = x_train.shape[0]
batch_size = 100
max_iterations = 2000
input_size = 784
hidden_size_list = [100, 100, 100, 100]
output_size = 47
iters_num = 10000 # 반복 횟수
learning_rate = 0.1

network = MultiLayerNet(input_size=input_size, hidden_size_list=hidden_size_list, output_size=output_size, 
                        activation='relu', weight_init_std='relu', weight_decay_lambda = 0)
optimizer = opt.SGD() # ???? AdaGrad일때 accuracy 변화 없음

train_loss_list = []
train_acc_list = []
test_acc_list = []

iter_per_epoch = int(max(train_size / batch_size, 1))

for i in range(iters_num):
    # 미니배치 획득
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    # 기울기 계산
    # grads = network.numerical_gradient(x_batch, t_batch)
    grads = network.gradient(x_batch, t_batch)
    optimizer.update(network.params, grads)

    loss = network.loss(x_batch, t_batch)
    train_loss_list.append(loss)

    if i % iter_per_epoch == 0:
        train_acc = network.accuracy(x_train, t_train)
        test_acc = network.accuracy(x_test, t_test)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)
        print("train acc, test acc | " + str(train_acc) + ", " + str(test_acc))

# 그래프 그리기
markers = {'train': 'o', 'test': 's'}
x = np.arange(len(train_acc_list))
plt.plot(x, train_acc_list, label='train acc')
plt.plot(x, test_acc_list, label='test acc', linestyle='--')
plt.xlabel("epochs")
plt.ylabel("accuracy")
plt.ylim(0, 1.0)
plt.legend(loc='lower right')
plt.show()
