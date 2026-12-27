import numpy as np
from .conv import _conv2d, col2im

class Tensor:
    def __init__(self,data,requires_grad=False):
        self.data=np.array(data, dtype=np.float32)
        self.requires_grad=requires_grad
        self.grad=None
        self._prev=()
        self._op=""
        self._backward = lambda: None

    @property 
    #so people can just use tensor.shape to call it rathar than tensor.shape()
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    #creating the operations
    def __add__(self, other):
        other = self._ensure_tensor(other)

        #creating next node and its attributes
        child=Tensor(self.data+other.data,requires_grad=self.requires_grad or other.requires_grad)
        if child.requires_grad:
            child._op="+"
            child._prev=(self,other)

        # in addition gradient of parent will be same as child
        def _backward():
            if self.requires_grad: # checking if ti atleast requires grad ( inputs and labels dont)
                self.accumulate_grad(child.grad)
            if other.requires_grad:
                other.accumulate_grad(child.grad)
        child._backward=_backward

        return child
    

    def __sub__(self, other):
        other = self._ensure_tensor(other)
        
        child=Tensor(self.data-other.data,requires_grad=self.requires_grad or other.requires_grad)
        if child.requires_grad:
            child._op="-"
            child._prev=(self,other)

        def backward():
            if self.requires_grad:
                self.accumulate_grad(child.grad)
            if other.requires_grad:
                other.accumulate_grad(-child.grad)
        child._backward=backward # storing the closure
        
        return child

    def __mul__(self, other):
        other = self._ensure_tensor(other)
        child = Tensor(self.data * other.data, requires_grad=self.requires_grad or other.requires_grad)
        if child.requires_grad:
            child._op = "*"
            child._prev = (self, other)

        # in mul , gradient will be child grad x other value  ( take example of c = a*b)
        # dc/da becomes b , so we multiply b and c.grad
        def backward():
            if self.requires_grad:
                self.accumulate_grad(child.grad*other.data)
            if other.requires_grad:
                other.accumulate_grad(child.grad*self.data)
        child._backward=backward # storing the closure
        
        return child

    def __truediv__(self, other):
        other = self._ensure_tensor(other)
        child = Tensor(self.data / other.data, requires_grad=self.requires_grad or other.requires_grad)
        
        if child.requires_grad:
            child._op = "/"
            child._prev = (self, other)
        
        def backward():
            if self.requires_grad:
                self.accumulate_grad(child.grad/other.data)
            if other.requires_grad:
                other.accumulate_grad(-child.grad*self.data/(other.data)**2)
        child._backward=backward # storing the closure        
        
        return child

    def __matmul__(self, other):
        other = self._ensure_tensor(other)
        child = Tensor(self.data @ other.data, requires_grad=self.requires_grad or other.requires_grad)
        if child.requires_grad:
            child._op = "@"
            child._prev = (self, other)

        # new stuff but when c=ab , dl/da = child grad@B.T , dl/db = A.T@child.grad
        def backward():
            if self.requires_grad:
                self.accumulate_grad(child.grad@other.data.T)
            if other.requires_grad:
                other.accumulate_grad(self.data.T@child.grad)
        child._backward=backward # storing the closure         
        
        return child



    def __pow__(self,n):
        child = Tensor(self.data ** n, requires_grad=self.requires_grad)
        if child.requires_grad:
            child._op = "**"
            child._prev = (self,)
        
        def backward():
            if self.requires_grad:
                self.accumulate_grad(child.grad*n*(self.data)**(n-1))
        child._backward=backward # storing the closure
        
        return child

    def __neg__(self):
        child = Tensor(-self.data, requires_grad=self.requires_grad)
        if child.requires_grad:
            child._op = "neg"
            child._prev = (self,)
        
        def backward():
            if self.requires_grad:
                self.accumulate_grad(-child.grad)
        child._backward=backward # storing the closure        
        return child

    # if user types in reverse order and digit add fails
    # it will check this
    def __radd__(self, other):
        other = self._ensure_tensor(other)
        return self.__add__(other)

    def __rmul__(self, other):
        other = self._ensure_tensor(other)
        return self.__mul__(other)

    def __rsub__(self, other):
        other = self._ensure_tensor(other)
        return other.__sub__(self)

    def __rtruediv__(self, other):
        other = self._ensure_tensor(other)
        return other.__truediv__(self)

    def sum(self):
        child = Tensor(self.data.sum(),requires_grad=self.requires_grad)

        if child.requires_grad:
            child._op = "sum"
            child._prev = (self,)
        
        def backward():
            if self.requires_grad:
                self.accumulate_grad(child.grad*np.ones_like(self.data))
        child._backward=backward # storing the closure        
        return child

    def mean(self):
        child = Tensor(self.data.mean(),requires_grad=self.requires_grad)

        if child.requires_grad:
            child._op = "mean"
            child._prev = (self,)
        
        def backward():
            if self.requires_grad:
                self.accumulate_grad(child.grad*np.ones_like(self.data)/self.data.size)
        child._backward=backward # storing the closure        
        return child


    # to convert other types into tensor as well
    def _ensure_tensor(self,other):
          if isinstance(other,Tensor):
                return other
          else:
                return Tensor(other)

    # for accumulation of grads:
    def accumulate_grad(self,grad):
        grad=self._unbroadcast(grad)
        if self.grad is None:
            self.grad=np.array(grad, dtype=np.float32, copy=True) # numpy issue of overwriting
        else:
            self.grad+=grad

    def _topological_sort(self):
        visited = set()
        topo=[]
        self.topo_sort(visited,topo)

        return topo

    # topological sort , finally use of DSA
    # making the topo list so we go backwards in nice order   
    def topo_sort(node , visited , topo):
        if node in visited:
            return
        visited.add(node)
        for parent in node._prev:
            parent.topo_sort(visited,topo)
        topo.append(node)
            
    def backward(self):
        topo=self._topological_sort()

        for node in topo:
            if node._prev != ():
                node.zero_grad()
                
        self.accumulate_grad(np.ones_like(self.data))
        for node in reversed(topo):
            node._backward()

    # like grad might become larger than data cause of broadcasting so to fix it:
    def _unbroadcast(self,grad):
        while(grad.ndim > self.data.ndim):
            grad=grad.sum(axis=0)
        for axis in range(len(self.data.shape)):
            if self.data.shape[axis]==1:
                grad=grad.sum(axis=axis,keepdims=True) # major mistake - .sum creates a new array so we have to reassign to grad
        return grad

    def zero_grad(self):
        self.grad=None

    def relu(self):
  
        #creating next node and its attributes
        child=Tensor(np.maximum(self.data,0), requires_grad=self.requires_grad)
        if child.requires_grad:
            child._op="relu"
            child._prev=(self,)

        # in relu gradient is 1 if fx > 0 else 0
        def _backward():
            if self.requires_grad: # checking if ti atleast requires grad ( inputs and labels dont)
                self.accumulate_grad(child.grad*(self.data>0)) 
        child._backward=_backward

        return child

    def softmax(self,axis=-1): # hardest to code
        shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
        exponentials = np.exp(shifted)
        probabilities = exponentials / np.sum(exponentials, axis=axis, keepdims=True)
        child = Tensor(probabilities, requires_grad=self.requires_grad)

        if child.requires_grad:
            child._op = "softmax"
            child._prev = (self,)

            def backward():
                weighted_grad = child.grad * child.data
                total = np.sum(weighted_grad, axis=axis, keepdims=True)
                self.accumulate_grad(child.data * (child.grad - total))

            child._backward = backward
        return child

    def cross_entropy(self,targets):
        batch_size = self.data.shape[0]
        shifted = self.data - np.max(self.data, axis=1, keepdims=True)
        log_probabilities = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        correct_log_probabilities = log_probabilities[np.arange(batch_size), targets]
        losses = -correct_log_probabilities
        child = Tensor(losses.mean(), requires_grad=self.requires_grad)

        if child.requires_grad:
            child._op = "cross_entropy"
            child._prev = (self,)
            probabilities = np.exp(log_probabilities)

            def backward():
                grad = probabilities.copy()
                grad[np.arange(batch_size), targets] -= 1
                self.accumulate_grad(child.grad * grad / batch_size)

            child._backward = backward
        return child

        
    def conv2d(self,kernel,stride=1,padding=0):
        kernel=self._ensure_tensor(kernel)
        result,windows=_conv2d(self.data,kernel.data,stride,padding)
        child=Tensor(result,requires_grad=self.requires_grad or kernel.requires_grad)
        if child.requires_grad:
            child._op="conv2d"
            child._prev=(self,kernel)

            def backward():
                grad=child.grad
                if grad.ndim==2:
                    grad=grad[None,None,:,:]
                filters=grad.shape[1]
                grad=grad.transpose(0,2,3,1).reshape(-1,filters)

                if kernel.requires_grad:
                    kernel.accumulate_grad((grad.T@windows).reshape(kernel.shape))
                if self.requires_grad:
                    kh,kw=kernel.shape[-2:]
                    patch_grads=grad@kernel.data.reshape(filters,-1)
                    self.accumulate_grad(col2im(patch_grads,self.shape,kh,kw,stride,padding))

            child._backward=backward
        return child

    def max_pool2d(self,kernel_size=2,stride=None):
        if stride is None: # default if it is kept none
            stride=kernel_size
        windows=np.lib.stride_tricks.sliding_window_view(self.data,(kernel_size,kernel_size),axis=(2,3))
        windows=windows[:,:,::stride,::stride]
        
        child=Tensor(np.max(windows,axis=(-2,-1)),requires_grad=self.requires_grad)
        winners = windows.reshape(*child.shape, kernel_size * kernel_size).argmax(axis=-1)
        if child.requires_grad:
            child._op='max_pooled'
            child._prev=(self,)

            def backward():
                image_grad=np.zeros_like(self.data)
                oh,ow=child.shape[-2:]
                for i in range(kernel_size):
                    for j in range(kernel_size):
                        contribution = child.grad * (winners == i * kernel_size + j)
                        image_grad[:, :, i:i+oh*stride:stride, j:j+ow*stride:stride] += contribution
                self.accumulate_grad(image_grad)
            child._backward=backward           
        
        
        return child
        
    def flatten(self):
        original_shape=self.shape
        
        child=Tensor(self.data.reshape(self.shape[0],-1),requires_grad=self.requires_grad)

        if child.requires_grad:
            child._op='flatten'
            child._prev=(self,)

            def backward():
                if self.requires_grad:
                    self.accumulate_grad(child.grad.reshape(original_shape))
            child._backward=backward

        return child