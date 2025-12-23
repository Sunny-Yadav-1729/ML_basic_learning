import pandas as pd
import numpy as np
class Mera_class_multi_regresion:
    def __init__(self) -> None:
        B = None
        intercpt = None
        pass
    
    def fit(self,x_train,y_train) -> None:
        x_train = np.array(x_train)
        y_train = np.array(y_train).reshape(-1,1)
        x_train = np.hstack((np.ones((x_train.shape[0], 1)), x_train))
        X = np.matrix(x_train)
        Y = np.matrix(y_train)
        print("size of X ",x_train.shape)
        print("size of y ",y_train.shape)
        x_m = X.T @ X
        y_m = X.T @ Y
        if np.linalg.det(x_m) != 0:
            x_inv = np.linalg.inv(x_m)
            self.B = x_inv @ y_m
            self.intercpt = self.B[0][0]
        else :
            print("not invertible due det(a) == 0")
        pass

    def predict(self,x_test) :
        x_test = np.array(x_test)
        x_test = np.hstack((np.ones((x_test.shape[0], 1)), x_test))
        X = np.matrix(x_test)
        Y_p = X @ self.B
        a = Y_p.flatten()
        return np.array(a).reshape(-1)
