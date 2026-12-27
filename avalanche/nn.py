import numpy as np
from .tensor import Tensor

class Module:
    def forward(self,x):
        raise NotImplementedError # so implementation will be done by subclass

    def __call__(self, x):
        return self.forward(x)

    def parameters(self):
        return []
    

    def zero_grad(self):
        parameters=self.parameters()
        for para in parameters:
            para.zero_grad()

class Linear(Module):
    def __init__(self,in_features,out_features,he_init=False): # adding he initialisation thing to improve
        if he_init:
            self.weight=Tensor(np.random.randn(in_features,out_features)*np.sqrt(2 / in_features),requires_grad=True)
        else:
            self.weight=Tensor(np.random.randn(in_features,out_features)*0.01,requires_grad=True)
        self.bias=Tensor(np.zeros(out_features),requires_grad=True)
    # assigning random weights and making bias array of zero

    def forward(self, x):
        return x@self.weight + self.bias

    def parameters(self):
        return [self.weight,self.bias]

class Conv2D(Module):
    def __init__(self,in_channels,out_channels,kernel_size,stride=1,padding=0):
        kh,kw=(kernel_size,kernel_size) if isinstance(kernel_size,(int,np.integer)) else kernel_size
        scale=np.sqrt(2/(in_channels*kh*kw))
        self.weight=Tensor(np.random.randn(out_channels,in_channels,kh,kw)*scale,requires_grad=True)
        self.bias=Tensor(np.zeros((out_channels,1,1)),requires_grad=True)
        self.stride=stride
        self.padding=padding

    def forward(self,x):
        return x.conv2d(self.weight,self.stride,self.padding)+self.bias

    def parameters(self):
        return [self.weight,self.bias]

class ReLU(Module):
    def forward(self, x):
        return x.relu()

    def parameters(self):
        return []

class Sequential(Module):
    def __init__(self,*layers):
        self.layers=layers

    def forward(self,x):
        for layer in self.layers:
            x=layer(x)
        return x

    def parameters(self):
        para = []
        for layer in self.layers:
            para.extend(layer.parameters())
        return para
        
class MaxPool2d(Module):
    def __init__(self,kernel_size,stride):
        self.kernel_size=kernel_size
        self.stride=stride

    def forward(self,x):
        result=x.max_pool2d(kernel_size=self.kernel_size,stride=self.stride)
        return result

class Flatten(Module):
    def forward(self,x):
        return x.flatten()
    