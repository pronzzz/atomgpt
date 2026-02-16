from atomgpt.model import GPT
from atomgpt.tokenizer import CharTokenizer
from atomgpt.evolution import Mutator

def test_mutation():
    print("Initializing model...")
    n_embd = 16
    n_head = 4
    n_layer = 1
    block_size = 8
    vocab_size = 10 
    
    model = GPT(vocab_size, n_embd, n_head, n_layer, block_size)
    print(f"Initial: Layers={model.n_layer}, Heads={model.n_head}")
    
    # helper
    def check_forward(desc):
        try:
            logits, _ = model(0, 0)
            print(f"Forward pass successful ({desc}).")
            return True
        except Exception as e:
            print(f"Forward pass failed ({desc}): {e}")
            return False

    check_forward("Initial")

    # Layer Ops
    print("\n--- Layer Mutation ---")
    model.add_layer()
    print(f"Layer added. Total: {model.n_layer}")
    check_forward("2 Layers")

    model.remove_layer()
    print(f"Layer removed. Total: {model.n_layer}")
    check_forward("1 Layer")

    # Head Ops
    print("\n--- Head Mutation ---")
    # Current n_head=4. n_embd=16. 
    # add_head logic: try n_head+1 (5). 16%5!=0. Try double (8). 16%8==0.
    
    model.add_head()
    print(f"Head added. Total: {model.n_head}")
    if model.n_head != 8:
        print("FAIL: Expected 8 heads.")
    
    check_forward("8 Heads")

    # Remove head
    # Current n_head=8. remove_head logic: try n_head-1 (7). 16%7!=0. Try halve (4). 16%4==0.
    model.remove_head()
    print(f"Head removed. Total: {model.n_head}")
    if model.n_head != 4:
        print("FAIL: Expected 4 heads.")
        
    check_forward("4 Heads")

if __name__ == "__main__":
    test_mutation()
