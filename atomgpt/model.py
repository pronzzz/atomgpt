import random
from .autograd import Value

class Module:
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0

    def parameters(self):
        return []

    def prune_weights(self, threshold=1e-4):
        """Sets weights with absolute value < threshold to 0."""
        for p in self.parameters():
            if abs(p.data) < threshold:
                p.data = 0.0

    def quantize(self, levels=127):
        """Quantizes parameters to 'levels' discrete steps."""
        # e.g. for range -1 to 1:
        # val -> round(val * levels) / levels
        for p in self.parameters():
            p.data = round(p.data * levels) / levels

class SparseLinear(Module):
    def __init__(self, nin, nout, weights_dict=None):
        # weights_dict: {(out_idx, in_idx): Value}
        self.nin = nin
        self.nout = nout
        self.w = weights_dict if weights_dict is not None else {}

    def __call__(self, x):
        # x is list of Values (nin)
        # output is list of Values (nout)
        
        # In dense linear: out[i] = sum(w[i][j] * x[j])
        # In sparse: we iterate only existing weights
        
        # We need to accumulate sums for each output index
        outs = [Value(0) for _ in range(self.nout)]
        
        # This is strictly slower for dense updates in Python, but efficient if very sparse
        for (out_idx, in_idx), w_val in self.w.items():
            outs[out_idx] += w_val * x[in_idx]
            
        return outs

    def shrink(self, new_nin, new_nout):
        """Prunes weights that are out of bounds for the new dimensions."""
        new_w = {}
        for (out_idx, in_idx), val in self.w.items():
            if out_idx < new_nout and in_idx < new_nin:
                new_w[(out_idx, in_idx)] = val
        self.w = new_w
        self.nin = new_nin
        self.nout = new_nout

    def parameters(self):
        return list(self.w.values())

    @staticmethod
    def from_linear(linear):
        """Converts a dense Linear layer to SparseLinear."""
        # Check density
        w = {}
        zeros = 0
        total = 0
        
        # linear.w is list of lists [nout][nin]
        for i, row in enumerate(linear.w):
            for j, val in enumerate(row):
                total += 1
                if val.data != 0:
                    w[(i, j)] = val
                else:
                    zeros += 1
                    
        print(f"Sparsifying: {zeros}/{total} params are zero ({zeros/total*100:.1f}% sparsity).")
        return SparseLinear(len(linear.w[0]), len(linear.w), w)

class Linear(Module):
    def __init__(self, nin, nout, std=0.08):
        self.w = [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]
    
    def __call__(self, x):
        # x is assumed to be a list of Values
        # w is (nout, nin)
        # return is list of Values of length nout
        return [sum((wi * xi for wi, xi in zip(wo, x)), Value(0)) for wo in self.w]

    def parameters(self):
        return [p for row in self.w for p in row]

class RMSNorm(Module):
    def __init__(self, n_embd):
        pass # microgpt rmsnorm has no learnable parameters
        
    def __call__(self, x):
        # x is list of Values
        # ms = mean square
        # sum of squares
        ss = sum((xi * xi for xi in x), Value(0))
        ms = ss * (len(x)**-1)
        scale = (ms + 1e-5)**-0.5
        return [xi * scale for xi in x]

class CausalSelfAttention(Module):
    def __init__(self, n_embd, n_head):
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        
        self.attn_wq = Linear(n_embd, n_embd)
        self.attn_wk = Linear(n_embd, n_embd)
        self.attn_wv = Linear(n_embd, n_embd)
        self.attn_wo = Linear(n_embd, n_embd)

    def __call__(self, x, layer_cache=None):
        # x is list of Values (token embedding)
        # layer_cache is a dict or object to store keys/values for past tokens
        # if this is training (whole sequence), structure is diff.
        
        # NOTE: microgpt.py processes one token at a time but needs access 
        # to ALL past keys/values for that sequence position.
        
        # However, the `gpt` function in microgpt.py takes `keys` and `values` lists.
        # We need to adapt that signature.
        
        # Let's clean up the signature. 
        # Standard pytorch: forward(x) where x is (B, T, C).
        # microgpt: gpt(token_id, pos_id, keys, values).
        # It runs ONE token at a time.
        
        # To keep it "atomic" but object oriented, let's keep the recurring state explicit.
        pass

    def parameters(self):
        return self.attn_wq.parameters() + self.attn_wk.parameters() + \
               self.attn_wv.parameters() + self.attn_wo.parameters()

class MLP(Module):
    def __init__(self, n_embd):
        self.c_fc = Linear(n_embd, 4 * n_embd)
        self.c_proj = Linear(4 * n_embd, n_embd)

    def __call__(self, x):
        h = self.c_fc(x)
        h = [hi.relu() for hi in h]
        out = self.c_proj(h)
        return out
    
    def parameters(self):
        return self.c_fc.parameters() + self.c_proj.parameters()

class Block(Module):
    def __init__(self, n_embd, n_head):
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        
        self.attn_wq = Linear(n_embd, n_embd)
        self.attn_wk = Linear(n_embd, n_embd)
        self.attn_wv = Linear(n_embd, n_embd)
        self.attn_wo = Linear(n_embd, n_embd)
        
        self.mlp = MLP(n_embd)
        self.norm1 = RMSNorm(n_embd)
        self.norm2 = RMSNorm(n_embd)

    def __call__(self, x, keys_cache, values_cache, layer_idx):
        # x: input embedding (list of Values)
        # keys_cache: list of keys for this layer
        # values_cache: list of values for this layer
        
        # Attention
        residual = x
        x_norm = self.norm1(x)
        
        q = self.attn_wq(x_norm)
        k = self.attn_wk(x_norm)
        v = self.attn_wv(x_norm)
        
        # Store k,v
        keys_cache.append(k)
        values_cache.append(v)
        
        # Multi-head attention
        x_attn = []
        for h in range(self.n_head):
            hs = h * self.head_dim
            q_h = q[hs : hs+self.head_dim]
            
            # Retrieve all past keys/values for this head
            # keys_cache is list of list of Values (one per timestep)
            # each element in keys_cache is size n_embd
            
            # We need to transpose/slice
            k_h = [ki[hs : hs+self.head_dim] for ki in keys_cache]
            v_h = [vi[hs : hs+self.head_dim] for vi in values_cache]
            
            # attention scores
            # q_h is (head_dim,)
            # k_h is (Time, head_dim)
            
            attn_logits = []
            for t in range(len(k_h)):
                # dot product q_h . k_h[t]
                dot = sum((q_h[j] * k_h[t][j] for j in range(self.head_dim)), Value(0))
                attn_logits.append(dot * (self.head_dim**-0.5))
                
            # softmax
            # (simple softmax impl)
            max_val = max((val.data for val in attn_logits), default=0)
            exps = [(val - max_val).exp() for val in attn_logits]
            sum_exps = sum(exps, Value(0))
            attn_weights = [e / sum_exps for e in exps]
            
            # weighted sum
            # v_h is (Time, head_dim)
            # attn_weights is (Time,)
            
            head_out = []
            for j in range(self.head_dim):
                weighted_sum = sum((attn_weights[t] * v_h[t][j] for t in range(len(v_h))), Value(0))
                head_out.append(weighted_sum)
                
            x_attn.extend(head_out)
            
        # Projection
        x_attn = self.attn_wo(x_attn)
        x = [r + a for r, a in zip(residual, x_attn)]
        
        # Capture attention weights for inspection
        # attn_weights is currently the weights for the LAST head processed in the loop?
        # A proper implementation should capture ALL heads.
        # But for 'atomic' simplicity, let's just return the last one for now, or lists of them.
        # Let's return the last one for simplicity/inspection.
        x_attn_weights = attn_weights 
        
        # MLP
        residual = x
        x_norm = self.norm2(x)
        x_mlp = self.mlp(x_norm)
        x = [r + m for r, m in zip(residual, x_mlp)]
        
        return x, x_attn_weights

    def parameters(self):
        return self.attn_wq.parameters() + self.attn_wk.parameters() + \
               self.attn_wv.parameters() + self.attn_wo.parameters() + \
               self.mlp.parameters()

    def parameters(self):
        return self.attn_wq.parameters() + self.attn_wk.parameters() + \
               self.attn_wv.parameters() + self.attn_wo.parameters() + \
               self.mlp.parameters()


class GPT(Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size):
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_layer = n_layer
        self.block_size = block_size
        
        # Embeddings
        # wte: (vocab_size, n_embd) -- simplified to list of list of Values
        self.wte = [[Value(random.gauss(0, 0.08)) for _ in range(n_embd)] for _ in range(vocab_size)]
        # wpe: (block_size, n_embd)
        self.wpe = [[Value(random.gauss(0, 0.08)) for _ in range(n_embd)] for _ in range(block_size)]
        
        self.blocks = [Block(n_embd, n_head) for _ in range(n_layer)]
        self.lm_head = Linear(n_embd, vocab_size)
        self.norm_f = RMSNorm(n_embd)

    def parameters(self):
        params = [p for row in self.wte for p in row] + \
                 [p for row in self.wpe for p in row]
        for block in self.blocks:
            params.extend(block.parameters())
        params.extend(self.lm_head.parameters())
        return params

    def __call__(self, token_id, pos_id, kv_cache=None):
        # kv_cache: list of (keys, values) for each layer
        # keys/values are lists of past vectors
        
        if kv_cache is None:
            # Initialize empty cache for all layers
            # Structure: list of [keys_list, values_list]
            kv_cache = [[[], []] for _ in range(self.n_layer)]
            
        tok_emb = self.wte[token_id]
        pos_emb = self.wpe[pos_id]
        x = [t + p for t, p in zip(tok_emb, pos_emb)]
        
        x = self.norm_f(x) # Pre-norm in original microgpt is weird, usually it's before blocks. 
        # Checking microgpt.py:
        # x = rmsnorm(x)
        # loop blocks:
        #   x = rmsnorm(x)
        #   attn...
        #   x = rmsnorm(x)
        #   mlp...
        
        # Wait, microgpt.py applies rmsnorm RIGHT AFTER embedding?
        # Line 112: x = rmsnorm(x)
        # Line 117: x = rmsnorm(x) (inside loop)
        
        # Let's stick to microgpt.py logic exactly for parity.
        x = self.norm_f(x) 
        
        # Capture attention weights from blocks
        self.last_attn_weights = []
        
        # Capture attention weights from blocks
        self.last_attn_weights = []
        
        for i, block in enumerate(self.blocks):
            keys, values = kv_cache[i]
            x, attn_w = block(x, keys, values, i)
            self.last_attn_weights.append(attn_w)
            
        logits = self.lm_head(x)
        return logits, kv_cache

    def add_layer(self):
        """Adds a new block to the top of the model."""
        new_block = Block(self.n_embd, self.n_head)
        self.blocks.append(new_block)
        self.n_layer += 1
        print(f"Mutated: Added layer. Total layers: {self.n_layer}")

    def remove_layer(self, index=-1):
        """Removes a block at the specified index (default: last)."""
        if self.n_layer <= 1:
            print("Mutated: Cannot remove layer, minimum 1 layer required.")
            return
        
        if -self.n_layer <= index < self.n_layer:
            self.blocks.pop(index)
            self.n_layer -= 1
            print(f"Mutated: Removed layer at index {index}. Total layers: {self.n_layer}")
        else:
            print(f"Mutation Failed: Index {index} out of bounds.")

    def add_head(self):
        """Attempts to add a head if n_embd is divisible by (n_head + 1)."""
        new_n_head = self.n_head + 1
        if self.n_embd % new_n_head != 0:
            # Try doubling?
            if self.n_embd % (self.n_head * 2) == 0:
                new_n_head = self.n_head * 2
            else:
                print(f"Mutation Failed: n_embd ({self.n_embd}) not divisible by new n_head ({new_n_head}).")
                return

        self.n_head = new_n_head
        # Update all blocks
        for block in self.blocks:
            block.n_head = self.n_head
            block.head_dim = self.n_embd // self.n_head
        
        print(f"Mutated: Added head(s). Total heads: {self.n_head}, Head dim: {self.n_embd // self.n_head}")

    def remove_head(self):
        """Attempts to remove a head if n_embd is divisible by (n_head - 1)."""
        if self.n_head <= 1:
            print("Mutation Failed: Cannot remove head, minimum 1 head required.")
            return

        new_n_head = self.n_head - 1
        if self.n_embd % new_n_head != 0:
             # Try halving?
            if self.n_head % 2 == 0 and self.n_embd % (self.n_head // 2) == 0:
                new_n_head = self.n_head // 2
            else:
                print(f"Mutation Failed: n_embd ({self.n_embd}) not divisible by new n_head ({new_n_head}).")
                return

        self.n_head = new_n_head
        # Update all blocks
        for block in self.blocks:
            block.n_head = self.n_head
            block.head_dim = self.n_embd // self.n_head

        print(f"Mutated: Removed head(s). Total heads: {self.n_head}, Head dim: {self.n_embd // self.n_head}")
        
    def shrink_embedding(self):
        """Reduces n_embd by removing the last 'slice' of dimensions.
        Must respect divisibility by n_head.
        """
        # Determine decrement size
        # We need to remove enough dimensions such that (n_embd - dec) % n_head == 0
        # actually, since n_embd is currently divisible by n_head, we just need to remove k * n_head dimensions.
        
        if self.n_embd <= self.n_head:
            print("Mutation Failed: Cannot shrink embedding further (n_embd <= n_head).")
            return
            
        # Let's remove exactly n_head dimensions
        decrement = self.n_head
        new_n_embd = self.n_embd - decrement
        
        # We need to slice all parameter matrices that depend on n_embd
        # Reference:
        # self.wte: (vocab_size, n_embd) -> (vocab_size, new_n_embd)
        # self.wpe: (block_size, n_embd) -> (block_size, new_n_embd)
        # Blocks:
        #   Linear layers (attn_w*, mlp_*)
        #   RMSNorm (no params but stateless logic handles size)
        
        # 1. Slice Embeddings
        self.wte = [row[:new_n_embd] for row in self.wte]
        self.wpe = [row[:new_n_embd] for row in self.wpe]
        
        # 2. Slice Blocks
        for block in self.blocks:
            # Attn weights are (n_embd, n_embd)
            # We need to resize them to (new_n_embd, new_n_embd)
            # Linear.w is (nout, nin)
            
            # WQ, WK, WV, WO: (n_embd, n_embd) -> (new_n_embd, new_n_embd)
            for linear in [block.attn_wq, block.attn_wk, block.attn_wv, block.attn_wo]:
                # Resize input dim (columns)
                linear.w = [row[:new_n_embd] for row in linear.w]
                # Resize output dim (rows)
                linear.w = linear.w[:new_n_embd]
                
            # MLP FC1: (4*n_embd, n_embd) -> (4*new_n_embd, new_n_embd)
            # Input dim (columns): n_embd -> new_n_embd
            block.mlp.c_fc.w = [row[:new_n_embd] for row in block.mlp.c_fc.w]
            # Output dim (rows): 4*n_embd -> 4*new_n_embd
            block.mlp.c_fc.w = block.mlp.c_fc.w[:4*new_n_embd]
            
            # MLP FC2: (n_embd, 4*n_embd) -> (new_n_embd, 4*new_n_embd)
            # Input dim (columns): 4*n_embd -> 4*new_n_embd
            if isinstance(block.mlp.c_proj, SparseLinear):
                 block.mlp.c_proj.shrink(4*new_n_embd, new_n_embd)
            else:
                block.mlp.c_proj.w = [row[:4*new_n_embd] for row in block.mlp.c_proj.w]
                # Output dim (rows): n_embd -> new_n_embd
                block.mlp.c_proj.w = block.mlp.c_proj.w[:new_n_embd]
            
            block.head_dim = new_n_embd // self.n_head
            
        # 3. Slice LM Head
        # lm_head: (vocab, n_embd) -> (vocab, new_n_embd)
        # Input dim (columns)
        self.lm_head.w = [row[:new_n_embd] for row in self.lm_head.w]
        
        print(f"Mutated: Shrunk embedding. n_embd: {self.n_embd} -> {new_n_embd}")
        self.n_embd = new_n_embd

    def resize_vocab(self, new_vocab_size):
        """
        Expands (or maintains) the vocabulary size.
        If new_vocab_size > current, adds new rows to wte and lm_head.
        """
        if new_vocab_size <= self.vocab_size:
            print("Mutation skipped: new vocab size must be larger.")
            return

        added_count = new_vocab_size - self.vocab_size
        print(f"Resizing vocab: {self.vocab_size} -> {new_vocab_size} (+{added_count} tokens)")
        
        # 1. Expand wte (Token Embeddings)
        # self.wte is list of lists [vocab_size][n_embd]
        import random
        from .autograd import Value
        
        for _ in range(added_count):
            # Initialize with small random values
            new_row = [Value(random.gauss(0, 0.02)) for _ in range(self.n_embd)]
            self.wte.append(new_row)
            
        # 2. Expand lm_head (Output Head)
        # self.lm_head.w is [vocab_size][n_embd] (if we follow standard Linear layout)
        # Wait, Linear is [nout][nin]. 
        # lm_head maps n_embd -> vocab_size. So nout=vocab_size, nin=n_embd.
        # So self.lm_head.w is [vocab_size][n_embd].
        
        for _ in range(added_count):
             new_row = [Value(random.gauss(0, 0.02)) for _ in range(self.n_embd)]
             self.lm_head.w.append(new_row)
             
        self.lm_head.nout = new_vocab_size
        self.vocab_size = new_vocab_size
        print(f"Mutated: Vocab resized to {self.vocab_size}")
