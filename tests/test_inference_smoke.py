from atomgpt.inference import generate

if __name__ == "__main__":
    print("Starting inference smoke test...")
    # Just run generation to see if it crashes
    generate()
    print("Inference smoke test passed!")
