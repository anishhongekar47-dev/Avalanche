import numpy as np
from .tensor import Tensor

class SGD:
    def __init__(self,parameters,lr=0.01):
        self.parameters=parameters
        self.lr=lr

    def step(self):
        for param in self.parameters:
            if param.grad is not None:
                param.data-=self.lr*param.grad

    def zero_grad(self):
        for param in self.parameters:
            param.zero_grad()

class Adam:
    def __init__(self,parameters,lr=0.001,beta1=0.9,beta2=0.999,eps=1e-8):
        self.parameters=parameters
        self.lr=lr
        self.beta1=beta1
        self.beta2=beta2
        self.eps=eps
        self.t=0
        self.m = [np.zeros_like(param.data) for param in self.parameters]
        self.v = [np.zeros_like(param.data) for param in self.parameters]

    def step(self):
        self.t+=1
        for i,param in enumerate(self.parameters):
            if param.grad is not None:
                self.m[i]=self.beta1*self.m[i]+(1-self.beta1)*param.grad
                self.v[i]=self.beta2*self.v[i]+(1-self.beta2)*param.grad**2
                m_corrected=self.m[i]/(1-self.beta1**self.t)
                v_corrected=self.v[i]/(1-self.beta2**self.t)

                param.data-=self.lr*m_corrected/(np.sqrt(v_corrected)+self.eps)

    def zero_grad(self):
            for param in self.parameters:
                param.zero_grad()

                