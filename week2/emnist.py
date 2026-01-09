import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 

#balanced_test_pathname = "/data/home/kseorang/deeplearning_basic/week2/archive/emnist-balanced-test.csv"
#balanced_train_pathname = "/data/home/kseorang/deeplearning_basic/week2/archive/emnist-balanced-train.csv"

# byclass_test_pathname = "/data/home/kseorang/deeplearning_basic/week2/archive/emnist-byclass-test.csv"
# byclass_train_pathname = "/data/home/kseorang/deeplearning_basic/week2/archive/emnist-byclass-train.csv"

# bymerge_test_pathname = "/data/home/kseorang/deeplearning_basic/week2/archive/emnist-bymerge-test.csv"
# bymerge_train_pathname = "/data/home/kseorang/deeplearning_basic/week2/archive/emnist-bymerge-train.csv"

# digits_test_pathname = "/data/home/kseorang/deeplearning_basic/week2/archive/emnist-digits-test.csv"
# digits_train_pathname = "/data/home/kseorang/deeplearning_basic/week2/archive/emnist-digits-train.csv"

letters_test_pathname = "/data/home/kseorang/deeplearning_basic/week2/archive/emnist-letters-test.csv"
letters_train_pathname = "/data/home/kseorang/deeplearning_basic/week2/archive/emnist-letters-train.csv"

# mnist_test_pathname = "/data/home/kseorang/deeplearning_basic/week2/archive/emnist-mnist-test.csv"
# mnist_train_pathname = "/data/home/kseorang/deeplearning_basic/week2/archive/emnist-mnist-train.csv"


# balanced_test_data = pd.read_csv(balanced_test_pathname)
# balanced_train_data = pd.read_csv(balanced_train_pathname)

# byclass_test_data = pd.read_csv(byclass_test_pathname)
# byclass_train_data = pd.read_csv(byclass_test_pathname)

# bymerge_test_data = pd.read_csv(bymerge_test_pathname)
# bymerge_train_data = pd.read_csv(bymerge_train_pathname)

# digits_test_data = pd.read_csv(digits_test_pathname)
# digits_train_data = pd.read_csv(digits_train_pathname)

letters_test_data = pd.read_csv(letters_test_pathname)
letters_train_data = pd.read_csv(letters_train_pathname)

# mnist_test_data = pd.read_csv(mnist_test_pathname)
# mnist_train_data = pd.read_csv(mnist_train_pathname)

x_test = np.array(letters_test_data.iloc[:,1:].values)
t_test = np.array(letters_test_data.iloc[:,0].values)

x_train = np.array(letters_train_data.iloc[:,1:].values)
t_train = np.array(letters_train_data.iloc[:,0].values)
# print(x_test.shape)
# print(t_test.shape)
# print(x_train.shape)
# print(t_train.shape)

x_train = x_train / 255.0
t_train = t_train / 255.0