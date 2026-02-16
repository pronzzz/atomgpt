from atomgpt.model import GPT
from atomgpt.diagnostics import HealthMonitor
from atomgpt.autograd import Value

def test_diagnostics():
    print("Initializing model...")
    model = GPT(10, 8, 2, 1, 8)
    monitor = HealthMonitor()
    
    print("\n--- Diagnostic Test ---")
    
    # 1. Normal Check
    print("Checking healthy model...")
    warnings = monitor.run_diagnostics(model)
    if not warnings:
        print("PASS: No warnings for healthy model.")
    else:
        print(f"FAIL: Unexpected warnings: {warnings}")
        
    # 2. Dead Neuron Injection
    print("\nInjecting dead neurons (zeroing all weights)...")
    for p in model.parameters():
        p.data = 0.0
        
    warnings = monitor.run_diagnostics(model)
    if any("High sparsity" in w for w in warnings):
        print(f"PASS: Detected dead neurons. ({warnings})")
    else:
        print(f"FAIL: Did not detect dead neurons. Got: {warnings}")
        
    # 3. Exploding Gradient Injection
    print("\nInjecting exploding gradients...")
    # Reset model to non-zero to avoid 'dead gradient' masking 'exploding'
    for p in model.parameters():
        p.data = 0.1
        # manually set gradient
        p.grad = 100.0 
        
    warnings = monitor.run_diagnostics(model)
    if any("Exploding gradient" in w for w in warnings):
        print(f"PASS: Detected exploding gradient. ({warnings})")
    else:
        print(f"FAIL: Did not detect exploding gradient. Got: {warnings}")

    # 4. Vanishing Gradient Injection
    print("\nInjecting vanishing gradients...")
    for p in model.parameters():
        p.grad = 1e-10
        
    warnings = monitor.run_diagnostics(model)
    if any("Vanishing gradient" in w for w in warnings):
        print(f"PASS: Detected vanishing gradient. ({warnings})")
    else:
        print(f"FAIL: Did not detect vanishing gradient. Got: {warnings}")

if __name__ == "__main__":
    test_diagnostics()
