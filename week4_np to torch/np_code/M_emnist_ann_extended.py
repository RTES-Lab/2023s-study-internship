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
# fig,axes = plt.subplots(3,5,figsize=(10,8))
# for i,ax in enumerate(axes.flat):
#     ax.imshow(x_test[i].reshape([28,28]))
#     ax.title(class_mapping[balanced_test_data[i+1]])
# plt.savefig('/data/home/kseorang/deeplearning_basic/emnist/code/results/balanced_datasets/emnist2.png')

# normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# 과적합을 만들기 위해 데이터 개수를 줄임
# x_train = x_train[:1000]
# t_train = t_train[:1000]

# max_epochs = 200
max_epochs = 10
train_size = x_train.shape[0]

batch_size = 128
input_size = 784 
hidden_size_list = [100,100,100,100,100]
output_size = 47

iters_num = 10000
learning_rate = 0.1
weight_decay_lambda = 0

# 네트워크 생성
network = MultiLayerNetExtended(input_size=input_size, hidden_size_list=hidden_size_list, output_size=output_size, 
                        activation='relu', weight_init_std='relu', weight_decay_lambda=weight_decay_lambda, use_batchnorm=True,
                        use_dropout=False, dropout_ratio=0.2)

# optimizer 설정
optimizer = opt.SGD(lr=learning_rate)

train_loss_list = []
train_acc_list = []
test_acc_list = []
predict_time = []

iter_per_epoch = int(max(train_size / batch_size, 1))

max_test_acc = 0
max_train_acc = 0
best_epoch = 0
epoch_cnt = 0

print(x_train.shape)
print(t_train.shape)

start = time.time()
for i in range(iters_num):
    # 미니배치 획득
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    grads = network.gradient(x_batch, t_batch)
    optimizer.update(network.params, grads)

    if i % iter_per_epoch == 0:
        
        predict_start = time.time()
        train_acc = network.accuracy(x_train, t_train)
        test_acc = network.accuracy(x_test, t_test)
        predict_end = (time.time() - predict_start)

        predict_time.append(predict_end)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)
        
        print("epoch:" + str(epoch_cnt) + ", train acc:" + str(train_acc) + ", test acc:" + str(test_acc))

        if (max_test_acc < test_acc):
            max_train_acc = train_acc # 최고 test acc에서의 train acc 저장
            max_test_acc = test_acc # 최고 test acc에서의 test acc 저장 
            best_epoch = epoch_cnt # 최고 test acc에서의 에폭 저장
            best_W = network.save() # 최고 test acc에서의 가중치, 편향 저장

        epoch_cnt += 1
        if epoch_cnt > max_epochs:
            break
end = (time.time() - start)
avg_predict_time = np.mean(predict_time)
print('learning time: ' + str(round(end, 3)) + 's')
print('average predict time: ' + str(round(avg_predict_time, 3)) + 's')
print('max_test_acc: ' + str(round(max_test_acc, 3)))


# # 그래프 그리기
# # markers = {'train': 'o', 'test': 's'}
# # x = np.arange(len(train_acc_list))
# # plt.plot(x, train_acc_list, label='train acc')
# # plt.plot(x, test_acc_list, label='test acc', linestyle='--')
# # plt.xlabel("epochs")
# # plt.ylabel("accuracy")
# # plt.ylim(0, 1.0)
# # plt.legend(loc='lower right')
# # plt.text(160, 0.9, 'max_train_acc: ' + str(round(max_train_acc, 3)))
# # plt.text(160, 0.7, 'max_test_acc: ' + str(round(max_test_acc, 3)))
# # plt.text(0.3, 0.9, 'learning time: ' + str(round(end, 3)) + 's')
# # # plt.title('weight_decay_lambda = 0.05, dropout_ratio=0.2')
# # plt.savefig('no.png')


