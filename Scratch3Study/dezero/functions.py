import numpy as np
import dezero
from dezero import utils
from dezero.core import Function, Variable, as_variable, as_array

# =============================================================================
# Basic functions: sin / cos / tanh / exp / log
# =============================================================================
class Sin(Function):
    def forward(self, x):
        y = np.sin(x)
        return y

    def backward(self, gy):
        x, = self.inputs
        gx = gy * cos(x)
        return gx

def sin(x):
    return Sin()(x)

class Cos(Function):
    def forward(self, x):
        y = np.cos(x)
        return y

    def backward(self, gy):
        x, = self.inputs
        gx = gy * -sin(x)
        return gx

def cos(x):
    return Cos()(x)


class Tanh(Function):
    def forward(self, x):
        y = np.tanh(x)
        return y

    def backward(self, gy):
        y = self.outputs[0]()
        gx = gy * (1 - y * y)
        return gx

def tanh(x):
    return Tanh()(x)
        

class MatMul(Function):
    def forward(self, x, W):
        y = x.dot(W)
        return y

    def badkward(self, gy):
        x, W = self.inputs
        gx = gy.dot(W.T)
        gW = x.T.dot(gy)
        return gx, gW

def matmul(x, W):
    return MatMul()(x, W)


    
