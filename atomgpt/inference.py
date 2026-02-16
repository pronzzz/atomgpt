import random
from .model import GPT
from .tokenizer import CharTokenizer

def softmax(logits):
    max_val = max((val.data for val in logits), default=0)
    exps = [(val - max_val).exp() for val in logits]
    sum_exps = sum(exps) # Value object
    return [e.data / sum_exps.data for e in exps] # return floats

def generate(model, idx, max_new_tokens, temperature=1.0):
    """
    Generates new tokens using the provided model.
    idx: list of integers (context)
    """
    for _ in range(max_new_tokens):
        # We only need the last block_size tokens for context
        idx_cond = idx[-model.block_size:]
        
        # Forward pass on the LAST token in the sequence (with KV cache if implemented, 
        # but here we'll just run forward on the single next step logic if model supports it, 
        # OR run the full sequence if model doesn't support incremental.
        # Our model.__call__ takes (token_id, pos, kv_cache).
        
        # To simplify usage without managing external KV cache loop here:
        # We really should just iterate one step.
        # But our current Model structure expects single token input + KV cache.
        
        # Proper generation loop:
        kv_cache = None
        # We need to pre-fill KV cache for the context 'idx'
        # This is expensive if we do it every step. 
        # For this simple implementation, let's assume we pass in the whole sequence 
        # and checking the next token. 
        
        # Wait, our model.__call__ is: model(token_id, pos, kv_cache) -> logits, kv_cache
        # So we must feed the context first.
        
        kv_cache = None
        for pos, t_id in enumerate(idx_cond):
            logits, kv_cache = model(t_id, pos, kv_cache)
            
        # logits is the output for the LAST token
        # sampling
        probs = softmax(logits)
        
        # Weighted random choice
        if temperature == 0.0:
            # Greedy
            token_id = list(probs).index(max(probs)) # awkward, probs are Values
        else:
            # Extract float values
            p_vals = probs # softmax returns floats already
            token_id = random.choices(range(len(p_vals)), weights=p_vals, k=1)[0]
            
        idx.append(token_id)
        
        # Check for BOS/EOS if applicable? 
        # In CharTokenizer, BOS is used.
        # If model generates BOS, we probably stop?
        # But 'idx' passed in might not have BOS.
        
    return idx

if __name__ == "__main__":
    # Test/Demo usage
    n_embd = 16
    n_head = 4
    n_layer = 1
    block_size = 16
    
    tokenizer = CharTokenizer()
    model = GPT(tokenizer.vocab_size, n_embd, n_head, n_layer, block_size)
    print("Generating samples (untrained/random)...")
    
    start_ids = [tokenizer.BOS]
    out_ids = generate(model, start_ids, max_new_tokens=10)
    print(tokenizer.decode(out_ids))
