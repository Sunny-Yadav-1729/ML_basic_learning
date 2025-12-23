import numpy as np 
#  Linear_Regression by OLS
class Linear_Regression:
    
    def __init__(self) -> None:
        self.coef_ = None
        self.intercept_ = None
        self.B = None
        pass

    def fit(self,x,y):
        x = np.array(x)
        y = np.array(y)
        x = np.insert(x,0,1,1)
        X = np.matrix(x)
        Y = np.matrix(y).reshape(-1,1)
        B = np.dot(( np.linalg.inv(np.dot(X.T,X)) ), np.dot( X.T,Y ))
        self.B = B
        self.intercept_ = np.array(B[0]).reshape(-1,)
        self.coef_ = np.array(B[1:]).reshape(-1,)
        
        print("intercept : ",self.intercept_)
        print("coef : ",self.coef_)
   
    def predict(self,x):
        x = np.array(x)
        x = np.insert(x,0,1,1)
        X = np.matrix(x)
        print(X.shape,np.array(self.B).shape)
        return np.array(X@self.B)
# By Gradeient Descent
class GD_Regression:
    
    def __init__(self,learning_rate = 0.01,echos=100) -> None:
        self.coef_ = None
        self.intercept_ = None
        self.lr = learning_rate
        self.echos = echos
        self.W = None
        pass

    def fit(self,x_train,y_train):
        x = x_train
        y = y_train
        row = x_train.shape[0]
        col = x_train.shape[1]
        self.coef_ = np.ones(col)
        self.intercept_ = 0


        for i in range(self.echos):
            
            slope_intercept = -2 * np.mean(y - (np.dot(x,self.coef_) + self.intercept_))
            slope_coef = -2 * np.dot(y - (np.dot(x,self.coef_) + self.intercept_),x)/len(y)
            
            self.intercept_ = self.intercept_ - (self.lr * slope_intercept)
            self.coef_ = self.coef_ - (self.lr * slope_coef)
        
        print("intercpet :",self.intercept_)
        print("coef_ :",self.coef_)
        self.W = np.array(self.coef_)
        self.W = np.insert(self.W,0,self.intercept_)
    

    def predict(self,x):
        x = np.array(x)
        x = np.insert(x,0,1,1)
        X = np.matrix(x)
        B = np.matrix(np.array(self.W)).reshape(-1,1)
        print(X.shape,np.array(B).shape)
        return np.array(X@B)

# ridge regression
class mera_ridge:
    def __init__(self,alpha = 0) -> None:
        self.intercept_ = None
        self.coef_ = None
        self.alpha = alpha
        pass
    def fit(self,x,y):
        x = np.array(x)
        y = np.array(y)
        x= np.insert(x,0,1,1)

        h = np.dot(self.alpha,np.identity(x.shape[1]))
        X = np.matrix(x)
        Y = np.matrix(y.reshape(-1,1))
    
        B = np.dot(np.linalg.inv(np.dot(X.T,X) + h),np.dot(X.T,Y))
        self.intercept_ = np.array(B[0]).reshape(-1)
        self.coef_ = np.array(B[1:]).reshape(-1)
        print(self.intercept_[0])
        print(self.coef_)

        

