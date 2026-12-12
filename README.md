# FHE-PPML: Fully Homomorphic Encryption for Privacy-Preserving Machine Learning

> **Research & Learning Context:** This repository is a hands-on learning and experimentation workspace developed as part of **Master's degree research** in Privacy-Preserving Machine Learning (PPML) and Fully Homomorphic Encryption (FHE).  
> **Current Scope & Disclaimer:** This repository implements and benchmarks multi-layer neural network inference in **OpenFHE 1.6 (`openfhe-python`)** using two CKKS-based approaches: **traditional bootstrapping** (`EvalBootstrap` with Chebyshev polynomial approximations) and **end-to-end homomorphic Functional Bootstrapping** (`EvalFBTNoDecoding` + `EvalHomDecoding` with trigonometric Hermite lookup tables). Both benchmark scripts currently use reduced cryptographic parameters (`SecurityLevel.HEStd_NotSet` and smaller cyclotomic ring dimensions) and synthetic network weights for local prototyping.

**FHE-PPML** explores and benchmarks neural network components using Fully Homomorphic Encryption (FHE), keeping sensitive data encrypted throughout the inference process while comparing polynomial activation approximations against discrete lookup-table (LUT) functional bootstrapping.

---

## 📂 Project Structure

The repository is organized into progressive modules covering single-neuron validation, multi-layer dense networks with traditional CKKS bootstrapping, and Functional Bootstrapping:

```text
fhe-ppml/
├── single_neuron/ (or silgle_neuron/)
│   └── test_ckks.py              # Validation of homomorphic operations for a single neuron.
├── multi_layer/
│   ├── 1layer-fhe.py             # Test of a homomorphic dense layer with SIMD vector packing.
│   ├── 2layer-fhe.py             # 2-layer homomorphic dense neural network without bootstrapping.
│   ├── 2layer-fhe-bootstrap.py   # 2-layer neural network using traditional FHE Bootstrapping.
│   ├── 4layer-bootstrap.py       # Deep 4-layer neural network using traditional FHE Bootstrapping.
│   └── Multi-layer.py            # Configurable N-layer MLP benchmark (Sigmoid/ReLU) with traditional EvalBootstrap and unified CSV logs.
├── functional_bootstrap/
│   └── multi-layer-func.py       # End-to-end homomorphic N-layer MLP benchmark using RLWE <-> CKKS Functional Bootstrapping (Hermite LUT).
└── README.md                     # Repository documentation.