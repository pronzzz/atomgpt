from atomgpt.training import train

if __name__ == "__main__":
    print("Starting mutation training smoke test...")
    # Train for 20 steps, mutate every 5 steps
    train(steps=20, batch_size=1, mutate_every=5)
    print("Mutation training smoke test passed!")
