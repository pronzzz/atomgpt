from atomgpt.model import GPT
from atomgpt.tokenizer import CharTokenizer
from atomgpt.visualizer import draw_dot
from atomgpt.analysis import print_attention, gradient_check

def test_visualizer():
    print("Initializing model...")
    n_embd = 8
    n_head = 2
    n_layer = 1
    block_size = 4
    vocab_size = 5
    
    model = GPT(vocab_size, n_embd, n_head, n_layer, block_size)
    
    print("Running single forward pass...")
    # Forward pass
    logits, _ = model(0, 0)
    loss = logits[0] # dummy loss
    
    # 1. Test Graphviz
    print("Generating DOT graph...")
    try:
        dot = draw_dot(loss)
        # dot.render('test_graph', view=False) 
        # We don't want to actually render files in test unless requested, 
        # but creating the object verifies the structure.
        print(f"Graph generated with {len(str(dot))} chars of DOT source.")
    except Exception as e:
        print(f"Graph generation failed: {e}")
        import traceback
        traceback.print_exc()

    # 2. Test Attention logging
    print("\nChecking attention weights...")
    if hasattr(model, 'last_attn_weights') and model.last_attn_weights:
        print(f"Found {len(model.last_attn_weights)} layers of attention info.")
        # Print first layer's attention
        print_attention(model.last_attn_weights[0])
    else:
        print("FAIL: No attention weights found.")

    # 3. Test Gradient Check
    print("\nRunning backward pass and gradient check...")
    loss.backward()
    gradient_check(model)

if __name__ == "__main__":
    test_visualizer()
