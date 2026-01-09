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

mapp = pd.read_csv("/data/home/kseorang/deeplearning_basic/emnist/archive/emnist-balanced-mapping.txt", delimiter = ' ',
                   index_col=0, header=None)
print("TMap: %s" %(mapp.shape))