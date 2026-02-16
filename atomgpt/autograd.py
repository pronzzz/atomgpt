import math

class Value:
    """
    Stores a single scalar value and its gradient.
    """
    __slots__ = ('data', 'grad', '_children', '_local_grads', '_op') 

    def __init__(self, data, children=(), local_grads=(), op=''):
        self.data = data                # scalar value
        self.grad = 0.0                 # gradient
        self._children = children       # children nodes
        self._local_grads = local_grads # local gradients w.r.t children
        self._op = op                   # operation that produced this node (for debug/vis)

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), (1, 1), '+')
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), (other.data, self.data), '*')
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data**other, (self,), (other * self.data**(other-1),), f'**{other}')
        return out

    def log(self):
        return Value(math.log(self.data), (self,), (1/self.data,), 'log')

    def exp(self):
        return Value(math.exp(self.data), (self,), (math.exp(self.data),), 'exp')

    def relu(self):
        out = Value(0 if self.data < 0 else self.data, (self,), (1 if self.data > 0 else 0,), 'ReLU')
        return out

    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1

    def backward(self):
        # topological order all of the children in the graph
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        # go one variable at a time and apply the chain rule to get its gradient
        self.grad = 1
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"
