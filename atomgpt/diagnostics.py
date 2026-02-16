import math

class HealthMonitor:
    def __init__(self):
        pass
        
    def check_gradients(self, model):
        """
        Checks for vanishing or exploding gradients.
        Returns list of warnings.
        """
        warnings = []
        params = model.parameters()
        grads = [p.grad for p in params if p.grad is not None]
        
        if not grads:
            return []
            
        max_grad = max(abs(g) for g in grads)
        
        # Norm
        norm_grad = math.sqrt(sum(g**2 for g in grads))
        
        if max_grad > 10.0:
            warnings.append(f"Exploding gradient detected (max={max_grad:.4f}).")
        
        if max_grad < 1e-6 and max_grad > 0:
             warnings.append(f"Vanishing gradient detected (max={max_grad:.8f}).")
             
        if norm_grad == 0:
            warnings.append("Dead gradient (norm=0).")
            
        return warnings

    def check_dead_neurons(self, model):
        """
        Checks if a significant portion of the model parameters are zero.
        (Using parameter sparsity as a proxy for dead neurons in this simple implementation,
         since we can't easily hook into ReLUs without a forward hook system).
        """
        warnings = []
        params = model.parameters()
        total = len(params)
        if total == 0:
            return []
            
        zeros = sum(1 for p in params if p.data == 0)
        sparsity = zeros / total
        
        if sparsity > 0.9:
            warnings.append(f"High sparsity detected ({sparsity*100:.1f}% parameters are 0).")
            
        return warnings

    def check_attention_collapse(self, model):
        """
        Checks if attention weights are collapsing to a single token.
        Uses model.last_attn_weights.
        """
        warnings = []
        if not hasattr(model, 'last_attn_weights') or not model.last_attn_weights:
            return []
            
        # Check last layer's last head
        # attn_weights is list of Values
        attn = model.last_attn_weights[-1]
        probs = [w.data for w in attn]
        
        if not probs:
            return []
            
        # Calculate Entropy
        # H = -sum(p * log(p))
        entropy = 0
        for p in probs:
            if p > 1e-9:
                entropy -= p * math.log(p)
                
        # Max entropy for N tokens is log(N)
        n = len(probs)
        max_entropy = math.log(n) if n > 0 else 0
        
        # If entropy is very close to 0, it means we are attending to 1 token only
        if entropy < 0.1 and n > 1:
            warnings.append(f"Attention collapse detected (entropy={entropy:.4f}).")
            
        return warnings

    def run_diagnostics(self, model):
        messages = []
        messages.extend(self.check_gradients(model))
        messages.extend(self.check_dead_neurons(model))
        messages.extend(self.check_attention_collapse(model))
        return messages
