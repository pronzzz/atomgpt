import random
from .model import GPT

class Mutator:
    def __init__(self, model: GPT):
        self.model = model

    def mutate(self):
        """
        Randomly selects a mutation operator and applies it to the model.
        """
        ops = [
            self.add_layer_op,
            self.remove_layer_op,
            self.add_head_op,
            self.remove_head_op,
            self.shrink_embedding_op,
            self.prune_weights_op,
            self.quantize_op,
            self.sparsify_op
        ]
        
        op = random.choice(ops)
        op()

    def add_layer_op(self):
        self.model.add_layer()

    def remove_layer_op(self):
        self.model.remove_layer()

    def add_head_op(self):
        self.model.add_head()

    def remove_head_op(self):
        self.model.remove_head()

    def shrink_embedding_op(self):
        self.model.shrink_embedding()

    def prune_weights_op(self):
        # 0.05 is a heuristic threshold; in real world would use gradient or percentile
        self.model.prune_weights(threshold=0.05)
        print("Mutated: Pruned small weights.")

    def quantize_op(self):
        self.model.quantize(levels=10) # Heavy quantization check
        print("Mutated: Quantized weights (simulated).")

    def sparsify_op(self):
        # Try to convert a random dense layer to sparse
        # Identify candidate layers
        # For now, let's look at the first block's MLP projection as a candidate
        if len(self.model.blocks) > 0:
            block = self.model.blocks[0]
            # Try to sparsify c_proj
            from .model import SparseLinear
            from .model import Linear
            
            if isinstance(block.mlp.c_proj, Linear):
                # Only convert if actually sparse? Force for now to test.
                # First prune it to ensure it's sparse
                self.model.prune_weights(0.1) 
                new_layer = SparseLinear.from_linear(block.mlp.c_proj)
                block.mlp.c_proj = new_layer
                print("Mutated: Converted MLP projection to SparseLinear.")
            else:
                print("Mutation Failed: Layer already sparse or invalid.")
        else:
            print("Mutation Failed: No blocks to sparsify.")

class FitnessEvaluator:
    def __init__(self):
        pass

    def evaluate(self, model, loss, param_count):
        """
        Calculate a fitness score. 
        Lower is better (like loss).
        We penalize parameter count to encourage efficiency.
        """
        # Simple fitness: loss + (penalty * num_params)
        # e.g. penalty = 1e-5
        
        return loss + (1e-5 * param_count)

class Population:
    def __init__(self, size=4, tokenizer=None):
        self.size = size
        self.tokenizer = tokenizer
        self.models = []
        self.optimizers = []
        self.generation = 0
        self.fitness_evaluator = FitnessEvaluator()
        
        # Initialize population
        from .model import GPT
        from .optimizer import AdamW
        
        for _ in range(size):
            # Start with standard config
            model = GPT(tokenizer.vocab_size, n_embd=16, n_head=4, n_layer=1, block_size=16)
            optimizer = AdamW(model.parameters(), lr=0.01)
            
            self.models.append(model)
            self.optimizers.append(optimizer)
            
    def step(self, doc):
        """
        Trains all models on the same document for one step.
        Returns list of losses.
        """
        losses = []
        from .autograd import Value
        
        tokens = [self.tokenizer.BOS] + self.tokenizer.encode(doc) + [self.tokenizer.BOS]
        n_tokens = min(self.models[0].block_size, len(tokens) - 1)
        
        def softmax(logits):
            max_val = max((val.data for val in logits), default=0)
            exps = [(val - max_val).exp() for val in logits]
            sum_exps = sum(exps, Value(0))
            return [e / sum_exps for e in exps]

        for i, model in enumerate(self.models):
            optimizer = self.optimizers[i]
            optimizer.zero_grad()
            
            kv_cache = None
            step_losses = []
            
            for pos in range(n_tokens):
                token_id = tokens[pos]
                target_id = tokens[pos+1]
                
                logits, kv_cache = model(token_id, pos, kv_cache)
                probs = softmax(logits)
                loss_t = -probs[target_id].log()
                step_losses.append(loss_t)
                
            loss = sum(step_losses, Value(0)) * (1.0 / len(step_losses))
            loss.backward()
            optimizer.step()
            
            losses.append(loss.data)
            
        return losses

    def evolve(self, current_losses):
        """
        Selection -> Culling -> Reproduction -> Mutation
        """
        print(f"\n--- Generation {self.generation} Evolution ---")
        self.generation += 1
        
        # 1. Calculate fitness
        scored_models = []
        for i, model in enumerate(self.models):
            loss = current_losses[i]
            params = len(model.parameters())
            fitness = self.fitness_evaluator.evaluate(model, loss, params)
            scored_models.append((fitness, i))
            
        # 2. Sort (lower fitness score is better)
        scored_models.sort(key=lambda x: x[0])
        
        # Print stats
        best_fitness, best_idx = scored_models[0]
        worst_fitness, worst_idx = scored_models[-1]
        print(f"Best Fitness: {best_fitness:.4f} (Model {best_idx}) | Worst: {worst_fitness:.4f} (Model {worst_idx})")
        
        # 3. Culling (Remove bottom 50%)
        n_survivors = self.size // 2
        survivor_indices = [idx for _, idx in scored_models[:n_survivors]]
        
        new_models = []
        new_optimizers = []
        
        from .optimizer import AdamW
        import copy
        
        # Keep survivors
        for idx in survivor_indices:
            new_models.append(self.models[idx])
            new_optimizers.append(self.optimizers[idx])
            
        # 4. Reproduction (Cloning)
        # Fill the rest of the slots by cloning survivors cyclically
        n_needed = self.size - len(new_models)
        
        for i in range(n_needed):
            parent_idx = i % len(survivor_indices)
            parent_model = new_models[parent_idx] # Note: referencing the ALREADY ADDED survivor
            
            # Deep copy is tricky with Value objects if we want to preserve history?
            # Actually, for a new model, we just want the weights.
            # But deepcopying a graph of 'Values' might be heavy. 
            # Ideally we serialize/deserialize or manually copy parameters.
            # For this prototype, we'll try a simpler approach: Re-init and copy data.
            
            child_model = copy.deepcopy(parent_model) # Python's deepcopy should handle object graph
            
            # Mutate the child
            mutator = Mutator(child_model)
            mutator.mutate()
            
            # Re-optimizer
            child_optimizer = AdamW(child_model.parameters(), lr=0.01)
            # (Note: Momentum is lost on cloning here, which is acceptable for "new birth")
            
            new_models.append(child_model)
            new_optimizers.append(child_optimizer)
            print(f"Born: Model cloned from survivor {survivor_indices[parent_idx]} and mutated.")
            
        self.models = new_models
        self.optimizers = new_optimizers
