import argparse
import csv
import math
import os
import random
import sys
import time


def configure_openfhe_path():
    """Prepend custom OpenFHE build directory to sys.path if provided via CLI or env var."""
    for idx, arg in enumerate(sys.argv):
        if arg == "--openfhe-path" and idx + 1 < len(sys.argv):
            custom_path = os.path.expanduser(sys.argv[idx + 1])
            if os.path.isdir(custom_path):
                sys.path.insert(0, custom_path)
            return
        if arg.startswith("--openfhe-path="):
            custom_path = os.path.expanduser(arg.split("=", 1)[1])
            if os.path.isdir(custom_path):
                sys.path.insert(0, custom_path)
            return

    env_path = os.environ.get("OPENFHE_PKG_PATH", "").strip()
    if env_path:
        expanded_path = os.path.expanduser(env_path)
        if os.path.isdir(expanded_path):
            sys.path.insert(0, expanded_path)


configure_openfhe_path()
import openfhe  # noqa: E402


# Unified CSV schema shared between traditional CKKS and Functional Bootstrapping benchmarks
UNIFIED_CSV_FIELDS = [
    "method",
    "layer",
    "activation",
    "neurons",
    "block_size",
    "batch_size",
    "ring_dim_exp",
    "security_level",
    "relu_degree",
    "p_bits",
    "fbt_order",
    "bound",
    "level_budget",
    "scaling_mod_size",
    "level_before_boot",
    "level_after_boot",
    "did_bootstrap",
    "max_abs_err",
    "mae",
    "mse",
    "setup_time_s",
    "layer_time_s",
    "repack_time_s",
    "boot_time_s",
    "total_step_time_s",
    "amortized_step_ms",
]


def get_layer_level_cost(activation, relu_degree):
    """Return the exact multiplicative level cost per intermediate layer.

    Costs reflect empirical OpenFHE measurements:
      - 1 level for weight multiplication
      - 3 levels for degree-3 Chebyshev logistic (sigmoid) OR 5-6 levels for ReLU
      - 1 level for inter-layer SIMD slot repacking
    """
    if activation == "sigmoid":
        return 5
    return 8 if relu_degree >= 15 else 7


def parse_args():
    """Parse command-line arguments for the CKKS MLP benchmark."""
    parser = argparse.ArgumentParser(
        description=(
            "Fictitious MLP inference in CKKS with traditional bootstrapping "
            "(configurable depth, activation, level budget, and unified CSV output)."
        )
    )
    # Environment / library path configuration
    parser.add_argument(
        "--openfhe-path",
        type=str,
        default=None,
        help="Optional path to a custom openfhe-python package directory (or set OPENFHE_PKG_PATH)",
    )

    # Network architecture arguments
    parser.add_argument(
        "--layers", type=int, default=4, help="Total number of network layers"
    )
    parser.add_argument(
        "--neurons", type=int, default=4, help="Number of neurons per layer"
    )
    parser.add_argument(
        "--block-size", type=int, default=4, help="Number of slots allocated per neuron"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="SIMD batch size (power of 2 >= neurons * block_size)",
    )
    parser.add_argument(
        "--activation",
        choices=["sigmoid", "relu"],
        default="sigmoid",
        help="Homomorphic activation function",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for network initialization"
    )

    # Cryptographic and polynomial approximation parameters
    parser.add_argument(
        "--ring-dim-exp",
        type=int,
        default=14,
        help="Cyclotomic ring dimension exponent (e.g., 14 -> 2^14)",
    )
    parser.add_argument(
        "--level-budget",
        type=int,
        default=4,
        help="Symmetric level budget for EvalBootstrap (e.g., 4 -> [4, 4])",
    )
    parser.add_argument(
        "--scaling-mod-size",
        type=int,
        default=55,
        help="Scaling modulus bit-size (higher values reduce post-bootstrap noise)",
    )
    parser.add_argument(
        "--layers-per-boot",
        type=int,
        default=2,
        help="Number of layers supported between consecutive bootstraps",
    )
    parser.add_argument(
        "--relu-degree",
        type=int,
        default=15,
        help="Chebyshev polynomial degree for ReLU approximation",
    )
    parser.add_argument(
        "--bound",
        type=float,
        default=4.0,
        help="Symmetric domain bound [-bound, bound] for Chebyshev polynomial approximation",
    )
    parser.add_argument(
        "--always-bootstrap",
        action="store_true",
        help="Force EvalBootstrap after every intermediate layer regardless of remaining levels",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Directory where the benchmark CSV will be saved",
    )
    return parser.parse_args()


def clear_activation(x, activation):
    """Evaluate exact clear-text activation for ground-truth comparison."""
    if activation == "sigmoid":
        return 1.0 / (1.0 + math.exp(-x))
    return max(0.0, x)


def generate_network(num_layers, num_neurons, block_size, seed, activation):
    """Generate deterministic input, weights, biases, and clear-text layer outputs."""
    rng = random.Random(seed)
    x_input = [rng.uniform(-0.5, 0.5) for _ in range(block_size)]

    layers = []
    expected_per_layer = []
    current_vec = list(x_input)

    for layer_idx in range(num_layers):
        in_dim = block_size if layer_idx == 0 else num_neurons
        weights = [
            [rng.uniform(-0.4, 0.4) for _ in range(in_dim)]
            for _ in range(num_neurons)
        ]
        biases = [rng.uniform(-0.1, 0.1) for _ in range(num_neurons)]
        layers.append((weights, biases))

        # Compute clear-text forward pass for error tracking
        next_vec = []
        for n_idx in range(num_neurons):
            linear_val = (
                sum(w * v for w, v in zip(weights[n_idx], current_vec))
                + biases[n_idx]
            )
            next_vec.append(clear_activation(linear_val, activation))

        expected_per_layer.append(next_vec)
        current_vec = next_vec

    return x_input, layers, expected_per_layer


def get_bootstrap_depth(level_budget, secret_key_dist):
    """Return bootstrap multiplicative depth across OpenFHE versions."""
    for cls_name in ("FHECKKSRNS", "CryptoContext"):
        cls = getattr(openfhe, cls_name, None)
        if cls is not None and hasattr(cls, "GetBootstrapDepth"):
            return cls.GetBootstrapDepth(level_budget, secret_key_dist)
    raise AttributeError("GetBootstrapDepth not found on FHECKKSRNS or CryptoContext.")


def create_crypto_context(args):
    """Initialize the CKKS crypto context and precompute bootstrapping tables."""
    parameters = openfhe.CCParamsCKKSRNS()
    secret_key_dist = openfhe.SecretKeyDist.UNIFORM_TERNARY
    parameters.SetSecretKeyDist(secret_key_dist)

    # Reduced security settings for local prototyping (use HEStd_128_classic for secure benchmarks)
    parameters.SetSecurityLevel(openfhe.SecurityLevel.HEStd_NotSet)
    parameters.SetRingDim(1 << args.ring_dim_exp)

    level_budget = [args.level_budget, args.level_budget]
    layer_cost = get_layer_level_cost(args.activation, args.relu_degree)
    # Include a 3-level safety margin so EvalBootstrap retains sufficient scale headroom
    levels_after_bootstrap = (args.layers_per_boot * layer_cost) + 3

    bootstrap_depth = get_bootstrap_depth(level_budget, secret_key_dist)
    total_depth = levels_after_bootstrap + bootstrap_depth

    parameters.SetMultiplicativeDepth(total_depth)
    parameters.SetFirstModSize(60)
    parameters.SetScalingModSize(args.scaling_mod_size)
    parameters.SetBatchSize(args.batch_size)

    cc = openfhe.GenCryptoContext(parameters)
    cc.Enable(openfhe.PKESchemeFeature.PKE)
    cc.Enable(openfhe.PKESchemeFeature.KEYSWITCH)
    cc.Enable(openfhe.PKESchemeFeature.LEVELEDSHE)
    cc.Enable(openfhe.PKESchemeFeature.ADVANCEDSHE)
    cc.Enable(openfhe.PKESchemeFeature.FHE)

    cc.EvalBootstrapSetup(level_budget, [0, 0], args.batch_size)
    return cc, total_depth


def get_required_rotations(num_neurons, block_size):
    """Collect all rotation indices needed for dot-product sums and slot repacking."""
    rotations = set()
    # Intra-block summation rotations
    for offset in range(1, block_size):
        rotations.add(offset)
    # Inter-layer cyclic compaction rotations
    for n_idx in range(1, num_neurons):
        rotations.add(n_idx * (block_size - 1))
    return sorted(rotations)


def pack_initial_input(cc, public_key, x_input, num_neurons, block_size, batch_size):
    """Replicate the initial input vector across every neuron's SIMD slot block."""
    packed = [0.0] * batch_size
    for n_idx in range(num_neurons):
        for b_idx in range(block_size):
            packed[n_idx * block_size + b_idx] = x_input[b_idx]
    ptxt = cc.MakeCKKSPackedPlaintext(packed)
    return cc.Encrypt(public_key, ptxt)


def eval_layer(cc, ctxt, weights, biases, layer_idx, args):
    """Evaluate one encrypted dense layer (linear transformation + polynomial activation)."""
    num_neurons = args.neurons
    block_size = args.block_size
    batch_size = args.batch_size
    in_dim = block_size if layer_idx == 1 else num_neurons

    # Pack weights aligned with each block's cyclic slot order
    weight_vec = [0.0] * batch_size
    for n_idx in range(num_neurons):
        cyclic_shift = 0 if layer_idx == 1 else n_idx
        for j in range(in_dim):
            src_idx = (j + cyclic_shift) % in_dim
            weight_vec[n_idx * block_size + j] = weights[n_idx][src_idx]

    # 1. Element-wise weight multiplication (consumes 1 multiplicative level)
    w_ptxt = cc.MakeCKKSPackedPlaintext(weight_vec)
    prod = cc.EvalMult(ctxt, w_ptxt)

    # 2. Accumulate dot product into the first slot of each neuron block (0 levels)
    acc = prod
    for offset in range(1, in_dim):
        acc = cc.EvalAdd(acc, cc.EvalRotate(prod, offset))

    # 3. Add bias at the leading slot of each neuron block (0 levels)
    bias_vec = [0.0] * batch_size
    for n_idx in range(num_neurons):
        bias_vec[n_idx * block_size] = biases[n_idx]
    z_ctxt = cc.EvalAdd(acc, cc.MakeCKKSPackedPlaintext(bias_vec))

    # 4. Apply Chebyshev polynomial activation over symmetric domain [-bound, bound]
    if args.activation == "sigmoid":
        return cc.EvalLogistic(z_ctxt, -args.bound, args.bound, 3)

    return cc.EvalChebyshevFunction(
        lambda x: max(0.0, x),
        z_ctxt,
        -args.bound,
        args.bound,
        args.relu_degree,
    )


def repack_layer(cc, ctxt, num_neurons, block_size, batch_size):
    """Compact active neuron outputs into cyclic SIMD blocks for the next layer (1 level)."""
    mask = [
        1.0 if (idx < num_neurons * block_size and idx % block_size == 0) else 0.0
        for idx in range(batch_size)
    ]
    masked = cc.EvalMult(ctxt, cc.MakeCKKSPackedPlaintext(mask))

    repacked = masked
    for n_idx in range(1, num_neurons):
        shift = n_idx * (block_size - 1)
        repacked = cc.EvalAdd(repacked, cc.EvalRotate(masked, shift))
    return repacked


def inspect_layer(cc, keys, ctxt, expected_clear, num_neurons, block_size):
    """Decrypt current ciphertext and compute MaxErr, MAE, and MSE against clear text."""
    ptxt = cc.Decrypt(ctxt, keys.secretKey)
    ptxt.SetLength(num_neurons * block_size)
    vals = ptxt.GetRealPackedValue()

    fhe_out = [vals[i * block_size] for i in range(num_neurons)]
    abs_errors = [abs(f - c) for f, c in zip(fhe_out, expected_clear)]
    sq_errors = [(f - c) ** 2 for f, c in zip(fhe_out, expected_clear)]

    max_err = max(abs_errors)
    mae = sum(abs_errors) / len(abs_errors)
    mse = sum(sq_errors) / len(sq_errors)
    return max_err, mae, mse


def main():
    args = parse_args()

    if args.batch_size < args.neurons * args.block_size:
        raise ValueError(
            f"--batch-size ({args.batch_size}) must be at least "
            f"neurons * block_size ({args.neurons * args.block_size})."
        )
    if args.neurons > args.block_size:
        raise ValueError(
            f"--neurons ({args.neurons}) cannot exceed --block-size ({args.block_size})."
        )

    os.makedirs(args.output_dir, exist_ok=True)
    deg_tag = args.relu_degree if args.activation == "relu" else 3
    out_csv = os.path.join(
        args.output_dir,
        f"bench_trad_L{args.layers}_N{args.neurons}_"
        f"{args.activation}_deg{deg_tag}_"
        f"b{args.level_budget}_s{args.scaling_mod_size}_ring{args.ring_dim_exp}.csv",
    )

    print(
        f"=== Traditional CKKS Benchmark | Layers: {args.layers} | Neurons: {args.neurons} | "
        f"Activation: {args.activation} | Bound: [-{args.bound}, {args.bound}] | "
        f"Budget: [{args.level_budget},{args.level_budget}] | "
        f"Scale: {args.scaling_mod_size} | RingDim: 2^{args.ring_dim_exp} ==="
    )

    # Setup CKKS context and cryptographic keys
    t_setup = time.time()
    cc, total_depth = create_crypto_context(args)
    layer_cost = get_layer_level_cost(args.activation, args.relu_degree)

    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    rot_indices = get_required_rotations(args.neurons, args.block_size)
    cc.EvalRotateKeyGen(keys.secretKey, rot_indices)
    cc.EvalBootstrapKeyGen(keys.secretKey, args.batch_size)
    setup_time = time.time() - t_setup

    # Maximum parallel inferences supported per ciphertext batch
    parallel_inferences = max(1, args.batch_size // (args.neurons * args.block_size))

    print(
        f"Setup + KeyGen completed in {setup_time:.2f}s | Total Depth: {total_depth} | "
        f"Parallel Samples: {parallel_inferences}\n"
    )

    # Generate network parameters and encrypt input
    x_input, layers, expected_per_layer = generate_network(
        args.layers, args.neurons, args.block_size, args.seed, args.activation
    )
    ctxt = pack_initial_input(
        cc, keys.publicKey, x_input, args.neurons, args.block_size, args.batch_size
    )

    rows = []
    for idx, (weights, biases) in enumerate(layers, start=1):
        t0 = time.time()
        ctxt = eval_layer(cc, ctxt, weights, biases, idx, args)
        layer_time = time.time() - t0

        level_before_boot = ctxt.GetLevel()
        max_err, mae, mse = inspect_layer(
            cc, keys, ctxt, expected_per_layer[idx - 1], args.neurons, args.block_size
        )

        repack_time = 0.0
        boot_time = 0.0
        did_bootstrap = False
        level_after_boot = level_before_boot

        if idx < args.layers:
            tr0 = time.time()
            ctxt = repack_layer(
                cc, ctxt, args.neurons, args.block_size, args.batch_size
            )
            repack_time = time.time() - tr0

            # Reserve 2 levels before the next bootstrap (64-bit FLEXIBLEAUTO requirement)
            min_levels_for_boot = 2
            next_layer_cost = (
                layer_cost if (idx + 1) < args.layers else (layer_cost - 1)
            )
            required_levels = next_layer_cost + (
                min_levels_for_boot if (idx + 1) < args.layers else 0
            )
            remaining_levels = total_depth - ctxt.GetLevel()
            if args.always_bootstrap or remaining_levels < required_levels:
                tb0 = time.time()
                ctxt = cc.EvalBootstrap(ctxt)
                boot_time = time.time() - tb0
                did_bootstrap = True

            level_after_boot = ctxt.GetLevel()

        total_step_time = layer_time + repack_time + boot_time
        amortized_step_ms = (total_step_time / parallel_inferences) * 1000.0

        print(
            f"[Layer {idx:2d}/{args.layers}] "
            f"Level: {level_before_boot:2d} -> {level_after_boot:2d} (boot={str(did_bootstrap):5s}) | "
            f"MaxErr: {max_err:.2e} | MAE: {mae:.2e} | MSE: {mse:.2e} | "
            f"Layer: {layer_time:.2f}s | Repack: {repack_time:.2f}s | Boot: {boot_time:.2f}s | "
            f"Total: {total_step_time:.2f}s (Amtz: {amortized_step_ms:.2f}ms)"
        )

        rows.append(
            {
                "method": "traditional",
                "layer": idx,
                "activation": args.activation,
                "neurons": args.neurons,
                "block_size": args.block_size,
                "batch_size": args.batch_size,
                "ring_dim_exp": args.ring_dim_exp,
                "security_level": "HEStd_NotSet",
                "relu_degree": deg_tag,
                "p_bits": "N/A",
                "fbt_order": "N/A",
                "bound": args.bound,
                "level_budget": args.level_budget,
                "scaling_mod_size": args.scaling_mod_size,
                "level_before_boot": level_before_boot,
                "level_after_boot": level_after_boot,
                "did_bootstrap": did_bootstrap,
                "max_abs_err": max_err,
                "mae": mae,
                "mse": mse,
                "setup_time_s": round(setup_time, 4),
                "layer_time_s": round(layer_time, 4),
                "repack_time_s": round(repack_time, 4),
                "boot_time_s": round(boot_time, 4),
                "total_step_time_s": round(total_step_time, 4),
                "amortized_step_ms": round(amortized_step_ms, 4),
            }
        )

    # Export metrics using the unified CSV schema
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=UNIFIED_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved to: {out_csv}")


if __name__ == "__main__":
    main()