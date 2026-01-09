"""
신경망 구현에 사용되는 layer(층)들을 정의한 파일
"""

import numpy as np
import fncs as fncs

# 은닉층
class ReLU:
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = (x <= 0) # x의 각 요소가 0보다 작거나 같으면 True, 그렇지 않으면 False로 구성된 배열
        out  = x.copy()
        out[self.mask] = 0
        
        return out
    
    def backward(self, dout):
        dout[self.mask] = 0
        dx = dout

        return dx
    
class Sigmoid:
    def __init__(self):
        self.out = None

    def forward(self, x):
        out = fncs.sigmoid(x)
        self.out = out

        return out
    
    def backward(self, dout):
        dx = dout * (1.0 - self.out) * self.out

        return dx

   
class Affine:
    def __init__(self, W, b):
        self.W = W
        self.b = b
        self.x = None
        self.dW = None
        self.db = None

    def forward(self, x):
        self.x = x
        out = np.dot(self.x, self.W) + self.b
        
        return out
    
    def backward(self, dout):
        dx = np.dot(dout, self.W.T)
        self.dW = np.dot(self.x.T, dout)
        self.db = np.sum(dout, axis=0)

        return dx
    
# 출력층
class SoftmaxWithLoss:
    def __init__(self):
        self.loss = None    # 손실함수
        self.y = None       # softmax 출력
        self.t = None       # 정답 레이블(원-핫)
    
    def forward(self, x, t):
        self.t = t
        self.y = fncs.softmax(x)
        self.loss = fncs.CEE(self.y, self.t)
        
        return self.loss

    def backward(self, dout = 1): 
        batch_size = self.t.shape[0]
        if self.t.size == self.y.size: # 정답 레이블이 원-핫 인코딩 형태일 때
            dx = (self.y - self.t) / batch_size
        else:
            dx = self.y.copy()
            dx[np.arange(batch_size), self.t] -= 1
            dx = dx / batch_size
        
        return dx
    
# 다양한 최적화 기법
class Dropout:
    def __init__(self, dropout_ratio = 0.5):
        self.dropout_ratio = dropout_ratio
        self.mask = None

    def forward(self, x, train_flag = True):
        if train_flag: # 훈련 단계
            self.mask = np.random.rand(*x.shape) > self.dropout_ratio
            return x * self.mask
        else: # 테스트 단계
            return x * (1.0 - self.dropout_ratio)
    
    def backward(self, dout):
        return dout * self.mask

    
class BatchNormalization:
    def __init__(self, gamma, beta, momentum=0.9, running_mean=None, running_var=None):
        self.gamma = gamma
        self.beta = beta
        self.momentum = momentum

        # 테스트 단계에서의 BN
        self.running_mean = running_mean
        self.running_var = running_var

        # backward 시에 사용할 중간 데이터
        self.batch_size = None
        self.xc = None
        self.std = None
        self.dgamma = None
        self.dbeta = None

    def forward(self, x, train_flag = True):
        if self.running_mean is None:
            self.running_mean = np.zeros(x.shape[1])
            self.running_var = np.zeros(x.shape[1])
                        
        if train_flag:
            mu = x.mean(axis=0)
            xc = x - mu
            var = np.mean(xc**2, axis=0)
            std = np.sqrt(var + 10e-7)
            xn = xc / std
            
            self.batch_size = x.shape[0]
            self.xc = xc
            self.xn = xn
            self.std = std
            self.running_mean = self.momentum * self.running_mean + (1-self.momentum) * mu
            self.running_var = self.momentum * self.running_var + (1-self.momentum) * var            
        else:
            xc = x - self.running_mean
            xn = xc / ((np.sqrt(self.running_var + 10e-7)))
            
        out = self.gamma * xn + self.beta 
        return out
    
    def backward(self, dout):
        dbeta = dout.sum(axis=0) 
        dgamma = np.sum(self.xn * dout, axis=0) 
        dxn = self.gamma * dout 
        dxc = dxn / self.std
        dstd = -np.sum((dxn * self.xc) / (self.std * self.std), axis=0)
        dvar = 0.5 * dstd / self.std
        dxc += (2.0 / self.batch_size) * self.xc * dvar
        dmu = np.sum(dxc, axis=0)
        dx = dxc - dmu / self.batch_size

        self.dbeta = dbeta
        self.dgamma = dgamma

        return dx



# class BatchNormalization: 
#     def __init__(self, gamma, beta, momentum=0.9, running_mean=None, running_var=None):
#         self.gamma = gamma
#         self.beta = beta
#         self.momentum = momentum
#         self.input_shape = None # 합성곱 계층은 4차원, 완전연결 계층은 2차원  

#         # 시험할 때 사용할 평균과 분산
#         self.running_mean = running_mean
#         self.running_var = running_var  
        
#         # backward 시에 사용할 중간 데이터
#         self.batch_size = None
#         self.xc = None
#         self.std = None
#         self.dgamma = None
#         self.dbeta = None

#     def forward(self, x, train_flag=True):
#         self.input_shape = x.shape
#         if x.ndim != 2:
#             N, C, H, W = x.shape
#             x = x.reshape(N, -1)

#         out = self.__forward(x, train_flag)
        
#         return out.reshape(*self.input_shape)
            
#     def __forward(self, x, train_flag):
#         if self.running_mean is None:
#             N, D = x.shape
#             self.running_mean = np.zeros(D)
#             self.running_var = np.zeros(D)
                        
#         if train_flag:
#             mu = x.mean(axis=0)
#             xc = x - mu
#             var = np.mean(xc**2, axis=0)
#             std = np.sqrt(var + 10e-7)
#             xn = xc / std
            
#             self.batch_size = x.shape[0]
#             self.xc = xc
#             self.xn = xn
#             self.std = std
#             self.running_mean = self.momentum * self.running_mean + (1-self.momentum) * mu
#             self.running_var = self.momentum * self.running_var + (1-self.momentum) * var            
#         else:
#             xc = x - self.running_mean
#             xn = xc / ((np.sqrt(self.running_var + 10e-7)))
            
#         out = self.gamma * xn + self.beta 
#         return out

#     def backward(self, dout):
#         if dout.ndim != 2:
#             N, C, H, W = dout.shape
#             dout = dout.reshape(N, -1)

#         dx = self.__backward(dout)

#         dx = dx.reshape(*self.input_shape)
#         return dx

#     def __backward(self, dout):
#         dbeta = dout.sum(axis=0) #
#         dgamma = np.sum(self.xn * dout, axis=0) #
#         dxn = self.gamma * dout #
#         dxc = dxn / self.std
#         dstd = -np.sum((dxn * self.xc) / (self.std * self.std), axis=0)
#         dvar = 0.5 * dstd / self.std
#         dxc += (2.0 / self.batch_size) * self.xc * dvar
#         dmu = np.sum(dxc, axis=0)
#         dx = dxc - dmu / self.batch_size
        
#         self.dgamma = dgamma
#         self.dbeta = dbeta
        
#         return dx
