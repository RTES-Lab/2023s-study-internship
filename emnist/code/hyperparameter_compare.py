# coding: utf-8
import pandas as pd
import sys, os
sys.path.append(os.pardir)
import matplotlib.pyplot as plt 
import numpy as np
import fncs as fncs
from multi_layer_net_extended import MultiLayerNetExtended
import optimizer as opt

# 데이터 불러오기
balanced_test_pathname = "archive\emnist-balanced-test.csv"
balanced_train_pathname = "archive\emnist-balanced-train.csv"
balanced_test_data = pd.read_csv(balanced_test_pathname)
balanced_train_data = pd.read_csv(balanced_train_pathname)

# 훈련 데이터, 학습 데이터 설정
x_train = np.array(balanced_train_data.iloc[:,1:].values)
t_train = np.array(balanced_train_data.iloc[:,0].values)
x_test = np.array(balanced_test_data.iloc[:,1:].values)
t_test = np.array(balanced_test_data.iloc[:,0].values)

x_train = x_train / 255.0
x_test = x_test / 255.0

# 결과를 빠르게 얻기 위해 훈련 데이터를 줄임
x_train = x_train[:500]
t_train = t_train[:500]

max_epochs = 201
train_size = x_train.shape[0]

batch_size = 128
input_size = 784 
hidden_size_list = [100, 100, 100, 100, 100]
output_size = 47

iters_num = 10000 
learning_rate = 0.1
weight_decay_lambda = lr

# 20%를 검증 데이터로 분할
validation_rate = 0.20
validation_num = int(x_train.shape[0] * validation_rate)
x_train, t_train = fncs.shuffle_dataset(x_train, t_train)
x_val = x_train[:validation_num]
t_val = t_train[:validation_num]
x_train = x_train[validation_num:]
t_train = t_train[validation_num:]

network = MultiLayerNetExtended(input_size=input_size, hidden_size_list=hidden_size_list, output_size=output_size, 
                        activation='relu', weight_init_std='relu', weight_decay_lambda=weight_decay_lambda, use_batchnorm=False,
                        use_dropout=False, dropout_ratio=0.2)

optimizer = opt.SGD(lr=lr)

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



# 하이퍼파라미터 무작위 탐색======================================
optimization_trial = 100
results_val = {}
results_train = {}
for _ in range(optimization_trial):
    # 탐색한 하이퍼파라미터의 범위 지정===============
    weight_decay = 10 ** np.random.uniform(-8, -4)
    lr = 10 ** np.random.uniform(-6, -2)
    # ================================================

    val_acc_list, train_acc_list = network.(lr, weight_decay)
    print("val acc:" + str(val_acc_list[-1]) + " | lr:" + str(lr) + ", weight decay:" + str(weight_decay))
    key = "lr:" + str(lr) + ", weight decay:" + str(weight_decay)
    results_val[key] = val_acc_list
    results_train[key] = train_acc_list

# 그래프 그리기========================================================
print("=========== Hyper-Parameter Optimization Result ===========")
graph_draw_num = 20
col_num = 5
row_num = int(np.ceil(graph_draw_num / col_num))
i = 0

for key, val_acc_list in sorted(results_val.items(), key=lambda x:x[1][-1], reverse=True):
    print("Best-" + str(i+1) + "(val acc:" + str(val_acc_list[-1]) + ") | " + key)

    plt.subplot(row_num, col_num, i+1)
    plt.title("Best-" + str(i+1))
    plt.ylim(0.0, 1.0)
    if i % 5: plt.yticks([])
    plt.xticks([])
    x = np.arange(len(val_acc_list))
    plt.plot(x, val_acc_list)
    plt.plot(x, results_train[key], "--")
    i += 1

    if i >= graph_draw_num:
        break

plt.show()
