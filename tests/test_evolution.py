from atomgpt.evolution import Population
from atomgpt.tokenizer import CharTokenizer

def test_evolution_mechanics():
    print("Testing Evolution Mechanics...")
    
    # Mock data/tokenizer
    tokenizer = CharTokenizer()
    
    # Init pop
    pop_size = 4
    population = Population(size=pop_size, tokenizer=tokenizer)
    
    print(f"Initial population size: {len(population.models)}")
    assert len(population.models) == pop_size
    
    # Dummy losses
    losses = [0.5, 0.1, 0.9, 0.2] # indices 1 and 3 are best
    
    print("Triggering evolve()...")
    population.evolve(losses)
    
    print(f"New population size: {len(population.models)}")
    assert len(population.models) == pop_size
    
    print("Evolution mechanics verification passed.")

if __name__ == "__main__":
    test_evolution_mechanics()
