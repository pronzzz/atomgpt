from atomgpt.evolution import Population
from atomgpt.tokenizer import CharTokenizer
from atomgpt.diagnostics import HealthMonitor
import random

def evolutionary_train(steps=100, pop_size=4, evolve_every=10):
    print(f"Starting Evolutionary Training (Pop Size: {pop_size})...")
    
    tokenizer = CharTokenizer()
    data = tokenizer.get_data()
    
    population = Population(size=pop_size, tokenizer=tokenizer)
    monitor = HealthMonitor()
    
    avg_loss_history = []
    
    for step in range(steps):
        # 1. Train Step
        doc = random.choice(data)
        losses = population.step(doc)
        
        avg_loss = sum(losses) / len(losses)
        avg_loss_history.append(avg_loss)
        
        if step % 5 == 0:
            print(f"Step {step}: Avg Loss {avg_loss:.4f} | Best Loss {min(losses):.4f}")
            
            # Run diagnostics on the best model
            best_model_idx = losses.index(min(losses))
            best_model = population.models[best_model_idx]
            warnings = monitor.run_diagnostics(best_model)
            if warnings:
                print(f"  [Diagnostics Warning]: {warnings}")
            
        # 2. Evolution Step
        if step > 0 and step % evolve_every == 0:
            # We pass the LATEST losses as the fitness proxy (noisy, but okay for SGD)
            population.evolve(losses)

    print("Evolutionary training complete.")

if __name__ == "__main__":
    evolutionary_train()
