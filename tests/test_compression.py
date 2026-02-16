from atomgpt.model import GPT
from atomgpt.tokenizer import CharTokenizer
from atomgpt.evolution import Mutator

def test_compression():
    print("Initializing model...")
    n_embd = 16
    n_head = 4
    n_layer = 1
    block_size = 8
    vocab_size = 10 
    
    model = GPT(vocab_size, n_embd, n_head, n_layer, block_size)
    print(f"Initial: n_embd={model.n_embd}")
    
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

    # Pruning Test
    print("\n--- Pruning Test ---")
    # artificially set a weight to 0.00001
    model.lm_head.w[0][0].data = 0.00001
    model.prune_weights(threshold=0.001)
    
    if model.lm_head.w[0][0].data == 0.0:
        print("Pruning successful: Weight set to 0.0")
    else:
        print(f"Pruning failed: Weight is {model.lm_head.w[0][0].data}")

    # Shrinking Test
    print("\n--- Shrinking Test ---")
    # Current n_embd=16, n_head=4. 
    # shrink_embedding should reduce by n_head (4) -> 12.
    
    model.shrink_embedding()
    if model.n_embd == 12:
        print(f"Shrinking successful. n_embd: {model.n_embd}")
    else:
        print(f"Shrinking failed. n_embd: {model.n_embd}")
        
    check_forward("Shrunk 16->12")
    
    # Shrinking Again
    model.shrink_embedding()
    if model.n_embd == 8:
        print(f"Shrinking successful. n_embd: {model.n_embd}")
    else:
        print(f"Shrinking failed. n_embd: {model.n_embd}")
        
    check_forward("Shrunk 12->8")

if __name__ == "__main__":
    test_compression()
