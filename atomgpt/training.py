import random
from .autograd import Value
from .model import GPT
from .tokenizer import CharTokenizer
from .optimizer import AdamW

def softmax(logits):
    max_val = max((val.data for val in logits), default=0)
    exps = [(val - max_val).exp() for val in logits]
    sum_exps = sum(exps, Value(0))
    return [e / sum_exps for e in exps]

from .evolution import Mutator

def train(steps=1000, batch_size=1, mutate_every=None):
    # Hyperparameters
    n_embd = 16
    n_head = 4
    n_layer = 1
    block_size = 16
    
    # Data
    tokenizer = CharTokenizer()
    data = tokenizer.get_data() # list of strings
    print(f"Data loaded: {len(data)} documents.")
    
    # Model
    model = GPT(tokenizer.vocab_size, n_embd, n_head, n_layer, block_size)
    print(f"Model initialized with {len(model.parameters())} parameters.")
    
    # Optimizer
    optimizer = AdamW(model.parameters(), lr=0.01)
    
    # Mutation
    mutator = Mutator(model)
    
    # Training Loop
    for step in range(steps):
        # Mutation Step
        if mutate_every and step > 0 and step % mutate_every == 0:
            print(f"\n[Step {step}] Triggering Mutation...")
            mutator.mutate()
            # Update optimizer with new parameters
            optimizer.update_params(model.parameters())
            print(f"Model now has {len(model.parameters())} parameters.")
            
        # Sample document
        doc = random.choice(data)
        tokens = [tokenizer.BOS] + tokenizer.encode(doc) + [tokenizer.BOS]
        n_tokens = min(block_size, len(tokens) - 1)
        
        # Forward pass
        # GPT processes sequence autoregressively or in parallel?
        # Microgpt does per-token forward pass in a loop for the sequence.
        
        # We need to maintain the KV cache for the sequence
        kv_cache = None
        losses = []
        
        # Reset gradients
        optimizer.zero_grad()
        
        # Process sequence
        for pos in range(n_tokens):
            token_id = tokens[pos]
            target_id = tokens[pos+1]
            
            logits, kv_cache = model(token_id, pos, kv_cache)
            
            # Loss Calculation (Cross Entropy)
            # Logits is list of Values (vocab_size)
            probs = softmax(logits)
            
            # Negative Log Likelihood
            # loss = -log(prob[target])
            loss_t = -probs[target_id].log()
            losses.append(loss_t)
            
        # Average loss for the document
        loss = sum(losses, Value(0)) * (1.0 / len(losses))
        
        # Backward pass
        loss.backward()
        
        # Update
        optimizer.step()
        
        if step % 50 == 0:
            print(f"Step {step}: Loss {loss.data:.4f}")

if __name__ == "__main__":
    train()
