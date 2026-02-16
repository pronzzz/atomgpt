from atomgpt.model import GPT, SparseLinear, Linear
from atomgpt.evolution import Mutator

def test_efficiency():
    print("Initializing model...")
    # small model
    model = GPT(10, 16, 4, 1, 16)
    
    # helper
    def check_forward(desc):
        try:
            logits, _ = model(0, 0)
            print(f"Forward pass successful ({desc}).")
            return True
        except Exception as e:
            print(f"Forward pass failed ({desc}): {e}")
            import traceback
            traceback.print_exc()
            return False

    check_forward("Initial")

    # 1. Quantization Test
    print("\n--- Quantization Test ---")
    # Store a weight
    w_val = model.lm_head.w[0][0].data
    print(f"Original weight: {w_val}")
    
    model.quantize(levels=10)
    w_q = model.lm_head.w[0][0].data
    print(f"Quantized (lvl=10): {w_q}")
    
    if w_val != w_q:
        print("Quantization changed weights.")
    else:
        print("Warning: Quantization might have been too subtle or weight was already 0.")

    check_forward("Quantized")

    # 2. Sparsity Test
    print("\n--- Sparsity Test ---")
    # Let's prune weights first to make it sparse
    model.prune_weights(0.2) # Aggressive pruning
    
    # Locate a linear layer to convert
    block = model.blocks[0]
    dense_layer = block.mlp.c_proj
    
    print(f"Converting MLP Projection to SparseLinear...")
    sparse_layer = SparseLinear.from_linear(dense_layer)
    
    # Replace in model
    block.mlp.c_proj = sparse_layer
    
    # Check if instance changed
    if isinstance(model.blocks[0].mlp.c_proj, SparseLinear):
        print("Layer successfully replaced with SparseLinear.")
    else:
        print("FAIL: Layer not replaced.")
        
    # Check forward pass with mixed dense/sparse layers
    check_forward("Sparse Layer Injected")
    
    # Identify parameter count
    params = model.parameters() # Should include sparse values now
    print(f"Total active parameters: {len(params)}")

if __name__ == "__main__":
    test_efficiency()
