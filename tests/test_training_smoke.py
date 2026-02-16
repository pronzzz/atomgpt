from atomgpt.training import train

if __name__ == "__main__":
    print("Starting smoke test...")
    train(steps=2, batch_size=1)
    print("Smoke test passed!")
