from atomgpt.model import GPT
from atomgpt.tokenizer import CharTokenizer

def test_vocab_expansion():
    print("Initializing...")
    tokenizer = CharTokenizer()
    initial_vocab_size = tokenizer.vocab_size
    print(f"Initial vocab size: {initial_vocab_size}")
    
    model = GPT(initial_vocab_size, 16, 4, 1, 16)
    
    # 1. Register new token
    print("\nRegistering new token 'TEST'...")
    new_id = tokenizer.register_token('TEST')
    print(f"New ID: {new_id}, New Vocab Size: {tokenizer.vocab_size}")
    
    if tokenizer.vocab_size != initial_vocab_size + 1:
        print("FAIL: Tokenizer vocab size did not increase.")
        return

    # 2. Resize Model Vocab
    print(f"\nResizing model to {tokenizer.vocab_size}...")
    model.resize_vocab(tokenizer.vocab_size)
    
    if model.vocab_size != tokenizer.vocab_size:
        print("FAIL: Model vocab size did not update.")
        return
        
    print(f"Model wte shape: len={len(model.wte)}")
    print(f"Model lm_head shape: len={len(model.lm_head.w)}")
    
    if len(model.wte) != tokenizer.vocab_size:
        print("FAIL: wte rows mismatch.")
        return

    if len(model.lm_head.w) != tokenizer.vocab_size:
        print("FAIL: lm_head rows mismatch.")
        return

    # 3. Forward pass with new token
    print("\nTesting forward pass with new token...")
    try:
        # Pass the new token ID
        logits, _ = model(new_id, 0)
        print("Forward pass successful.")
        
        # Check output logit size
        if len(logits) != tokenizer.vocab_size:
             print(f"FAIL: Logit size mismatch. Expected {tokenizer.vocab_size}, got {len(logits)}")
             return
             
    except Exception as e:
        print(f"Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return
        
    print("Vocab expansion verification passed.")

if __name__ == "__main__":
    test_vocab_expansion()
