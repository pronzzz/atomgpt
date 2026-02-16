# AtomGPT Architectural Guide

AtomGPT is designed to be a transparent, educational, and experimental platform for understanding GPT models and evolutionary algorithms. It is built from scratch in Python with zero external dependencies (standard library only).

## Core Components

### 1. Autograd Engine (`atomgpt.autograd`)

At the heart of AtomGPT is a lightweight autograd engine.

- **`Value` Object**: Wraps a scalar value and tracks its history (operations and children) to build a dynamic computation graph.
- **Backpropagation**: Calling `.backward()` on a `Value` (typically the loss) triggers a topological sort of the graph and applies the chain rule to calculate gradients for all leaf nodes.
- **Operations**: Supports basic arithmetic (`+`, `-`, `*`, `/`, `**`) and activation functions (`relu`, `log`, `exp`).

### 2. The GPT Model (`atomgpt.model`)

The model architecture mimics the standard GPT-2 design but is implemented using our custom `Value` objects.

- **Structure**:
  - `Embedding`: Token and positional embeddings.
  - `Block`: Multiple transformer blocks containing:
    - `CausalSelfAttention`: Multi-head self-attention with causal masking.
    - `MLP`: Feed-forward network with ReLU activation.
    - `RMSNorm`: Root Mean Square Layer Normalization.
  - `LM Head`: Linear layer projecting back to vocabulary size.
- **Key Feature**: The model is defined dynamically. Changing `n_layer`, `n_head`, or `n_embd` adjusts the graph construction immediately.

### 3. Evolutionary Dynamics (`atomgpt.evolution`)

AtomGPT includes an evolutionary framework to evolve the model architecture itself, not just train weights.

- **Population**: Manages a collection of `GPT` instances.
- **Mutator**: Applies random genetic mutations to a model:
  - `add_layer() / remove_layer()`
  - `add_head() / remove_head()`
  - `shrink_embedding()`
  - `prune_weights()`
  - `quantize()`
- **Selection**: Models are evaluated based on a fitness function (Loss + Parameter Penalty) to encourage efficiency. The fittest survive and reproduce (clone + mutate).

## File Structure

- `microgpt.py`: A standalone, single-file implementation of the core GPT logic. Perfect for understanding the "atomic" essence.
- `forge.py`: The evolutionary training script. It initializes a population and runs the evolutionary loop.
- `atomgpt/`: The package containing modularized components.

## educational use

To truly understand how GPT works, read `microgpt.py`. It strips away all frameworks (PyTorch, TensorFlow) and shows the raw mathematical operations required to build a language model.
