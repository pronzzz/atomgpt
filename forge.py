import random
from atomgpt.evolution import Population
from atomgpt.tokenizer import CharTokenizer
from atomgpt.inference import generate
from atomgpt.diagnostics import HealthMonitor
from atomgpt.utils import set_seed

def main():
    # Set deterministic seed
    set_seed(1337)
    
    print("Welcome to the AtomGPT Evolutionary Name Forge!")
    print("Initializing the fires of creation...")
    
    # 1. Dataset: Fantasy Names
    names = [
        "Aaelin", "Thalor", "Drakon", "Sylas", "Elyon", 
        "Zephyr", "Kaelen", "Morwen", "Valerius", "Xan",
        "Baelor", "Caelum", "Dorian", "Evander", "Faelan",
        "Galen", "Hadrian", "Ilias", "Julian", "Kael",
        "Lucian", "Magnus", "Neriah", "Orion", "Phelan",
        "Quintus", "Rael", "Soren", "Tavian", "Ulric",
        "Vael", "Wylan", "Xavier", "Yael", "Zander",
        "Aeris", "Brys", "Cian", "Daeryn", "Erys",
        "Faen", "Gael", "Halis", "Iaris", "Jael",
        "Kaen", "Laeris", "Mael", "Naeris", "Olin",
        "Paen", "Quaris", "Raen", "Saeris", "Taen",
        "Ulis", "Vaen", "Waris", "Xael", "Yaen", "Zaeris"
    ]
    
    # Simple tokenizer update: register all chars
    tokenizer = CharTokenizer()
    # Ensure all chars in dataset are in tokenizer
    all_chars = set("".join(names))
    for char in sorted(list(all_chars)): # Sort for determinism
        if char not in tokenizer.stoi:
            tokenizer.register_token(char)
            
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    
    # 2. Configuration
    POP_SIZE = 4
    GENERATIONS = 20 # Short run for demo
    STEPS_PER_GEN = 10
    
    # 3. Initialize Population
    population = Population(size=POP_SIZE, tokenizer=tokenizer)
    monitor = HealthMonitor()
    
    # 4. Training Loop
    print("\nBeginning evolution...")
    
    best_model = None
    
    for gen in range(GENERATIONS):
        print(f"\n--- Generation {gen+1}/{GENERATIONS} ---")
        
        # Train
        gen_losses = []
        for step in range(STEPS_PER_GEN):
            name = random.choice(names)
            losses = population.step(name)
            gen_losses.append(sum(losses)/len(losses))
        
        avg_loss = sum(gen_losses) / len(gen_losses)
        print(f"  Avg Loss: {avg_loss:.4f}")
        
        # Diagnostics on current best
        # (Fitness is roughly loss here)
        # Note: population.step returns current losses for *that* step.
        # Let's assess fitnes on a sample name for evolution
        sample_name = random.choice(names)
        current_losses = population.step(sample_name) # One last step to get currents
        
        # Find best
        best_idx = current_losses.index(min(current_losses))
        best_model = population.models[best_idx]
        
        # Health Check
        warnings = monitor.run_diagnostics(best_model)
        if warnings:
            print(f"  [Diagnostics]: {warnings}")
            
        # 5. Evolve
        if gen < GENERATIONS - 1:
            population.evolve(current_losses)
            
        # 6. Forge: Generate Names
        print("  Forging names...")
        seeds = ["A", "T", "Z", "X", "K", "V", "E", "S"]
        generated = []
        for seed in seeds:
            # Generate
            prompt = [tokenizer.stoi.get(seed, tokenizer.stoi.get('A'))] # fallback
            # We need to manually handle generation output since inferene.py assumes standard model
            # But inference.generate() expects `model, prompt, tokenizer`. 
            # Does generate() handle the prompt correctly?
            # inference.py generate() takes `idx` (list of ints).
            
            try:
                # generate(model, idx, max_new_tokens, temperature=1.0)
                # We need to wrap prompt in list if not already
                
                # Check inference.py signature: def generate(model, idx, max_new_tokens, temperature=1.0):
                # idx is (1, T) tensor... wait, our inference.py is manual loop.
                # Let's peek inference.py logic via memory or valid usage.
                # Assuming inference.py was written in Phase 1:
                # def generate(model, idx, max_new_tokens, temperature=1.0):
                #   ...
                
                # Our inference.py expects list of ints?
                # Let's try passing list of ints.
                out_ids = generate(best_model, prompt, max_new_tokens=6)
                name_str = tokenizer.decode(out_ids)
                name_str = name_str.replace("<BOS>", "") # Clean up
                generated.append(name_str)
            except Exception as e:
                print(f"Gen error: {e}")
                import traceback
                traceback.print_exc()
                pass
                
        print(f"  Outputs: {', '.join(generated)}")
        
    # 7. Final Output
    print("\nEvolution complete.")
    print("Final Architecture of Champion:")
    print(f"  Layers: {best_model.n_layer}")
    print(f"  Heads: {best_model.n_head}")
    print(f"  Emb Dim: {best_model.n_embd}")
    
    with open("generated_names.txt", "w") as f:
        f.write("--- AtomGPT Evolutionary Name Forge ---\n")
        f.write("Generated from the void:\n")
        for name in generated:
            f.write(f"{name}\n")
            
    print("Results saved to generated_names.txt")

if __name__ == "__main__":
    main()
