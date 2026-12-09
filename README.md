# FHE-PPML: Fully Homomorphic Encryption for Privacy-Preserving Machine Learning

> **Research & Learning Context:** This repository is a hands-on learning and experimentation workspace developed as part of **Master's degree research** in Privacy-Preserving Machine Learning (PPML) and Fully Homomorphic Encryption (FHE).  
> **Current Scope:** For now, this repository implements neural network inference using **OpenFHE** and the **CKKS** scheme exclusively with **traditional bootstrapping** (`EvalBootstrap`) to refresh ciphertext noise budgets across multi-layer architectures.

**FHE-PPML** explores and implements neural network components using Fully Homomorphic Encryption (FHE), keeping sensitive data encrypted throughout the inference process while performing arithmetic and polynomial activation approximations directly on ciphertexts.

---

## 📂 Project Structure

The repository is organized into modules for testing single-neuron logic, simple dense layers, and multi-layer architectures (with and without traditional CKKS bootstrapping):

```text
fhe-ppml/
├── single_neuron/ (or silgle_neuron/)
│   └── test_ckks.py              # Validation of homomorphic operations for a single neuron.
├── multi_layer/
│   ├── 1layer-fhe.py             # Test of a homomorphic dense layer with SIMD vector packing.
│   ├── 2layer-fhe.py             # 2-layer homomorphic dense neural network without bootstrapping.
│   ├── 2layer-fhe-bootstrap.py   # 2-layer neural network using traditional FHE Bootstrapping.
│   ├── 4layer-bootstrap.py       # Deep 4-layer neural network using traditional FHE Bootstrapping.
│   └── Multi-layer.py            # Configurable N-layer MLP benchmark (Sigmoid/ReLU) with traditional EvalBootstrap and CSV logs.
└── README.md                     # Repository documentation.