from .autograd import Value
import math

def gradient_check(model):
    """
    Prints statistics about the gradients in the model.
    Useful for detecting vanishing/exploding gradients.
    """
    params = model.parameters()
    
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        print("No gradients found.")
        return

    max_grad = max(abs(g) for g in grads)
    mean_grad = sum(abs(g) for g in grads) / len(grads)
    # Norm
    norm_grad = math.sqrt(sum(g**2 for g in grads))
    
    print(f"Gradient Check: Max={max_grad:.6f}, Mean={mean_grad:.6f}, Norm={norm_grad:.6f}")
    
    # Heuristics
    if max_grad > 10.0:
        print("WARNING: Exploding gradients detected!")
    if max_grad < 1e-6:
        print("WARNING: Vanishing gradients detected!")

def print_attention(attn_weights, tokens=None):
    """
    Prints a simple ASCII representation of attention weights.
    attn_weights: list of Values (from 0 to 1) representing attention to past tokens.
    """
    # attn_weights is for a single query token attending to N past tokens.
    
    print("Attention Weights:")
    vals = [w.data for w in attn_weights]
    
    if tokens:
        # Print token + weight
        for t, v in zip(tokens, vals):
            bar = "#" * int(v * 20)
            print(f"{t:>10} | {v:.4f} {bar}")
    else:
        print(vals)
