import numpy as np
class model:
    def __init__(self) -> None:
        self.m = 0
        self.b = 0
        pass
    def fit(self,x,y):
        x = np.array(x)[:,0]
        y = np.array(y)[:,0]
        self.m =((((x - x.mean())*(y-y.mean())).sum())/(((x-x.mean())**2).sum()))
        self.b = (y.mean() - self.m*x.mean() )
        print(self.m,self.b)
        pass
    def predict(self,x) -> None:
        a = x*self.m + self.b
        return  a
