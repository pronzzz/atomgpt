import math

class AdamW:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params = params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.m = [0.0] * len(params)
        self.v = [0.0] * len(params)
        self.t = 0

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None: 
                continue
                
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * p.grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * p.grad**2
            
            # Bias correction
            m_hat = self.m[i] / (1 - self.beta1**self.t)
            v_hat = self.v[i] / (1 - self.beta2**self.t)
            
            p.data -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        for p in self.params:
            p.grad = 0.0

    def update_params(self, new_params):
        """
        Updates the usage of parameters, preserving momentum state for existing parameters.
        """
        # Create a mapping from param object id to its state
        state_map = {}
        for i, p in enumerate(self.params):
            state_map[id(p)] = (self.m[i], self.v[i])
            
        self.params = new_params
        self.m = [0.0] * len(new_params)
        self.v = [0.0] * len(new_params)
        
        # Restore state
        for i, p in enumerate(self.params):
            if id(p) in state_map:
                m_val, v_val = state_map[id(p)]
                self.m[i] = m_val
                self.v[i] = v_val
