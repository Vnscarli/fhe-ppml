import argparse
import cmath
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
    "amortized_step_time_ms",
]


def parse_args():
    """Parse command-line arguments for the CKKS Functional Bootstrapping MLP benchmark."""
    parser = argparse.ArgumentParser(
        description=(
            "Fictitious MLP inference in CKKS with Functional Bootstrapping "
            "(hybrid RLWE/CKKS + Trigonometric Hermite LUT) with unified CSV output."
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
        help="Activation function for LUT",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for network initialization"
    )

    # Cryptographic and Functional Bootstrapping (FBT) parameters
    parser.add_argument(
        "--ring-dim-exp",
        type=int,
        default=12,
        help="Cyclotomic ring dimension exponent (e.g., 12 -> 2^12)",
    )
    parser.add_argument(
        "--p-bits",
        type=int,
        default=8,
        help="Bit precision of the LUT domain Z_p (e.g., 8 -> p=256)",
    )
    parser.add_argument(
        "--q-bits",
        type=int,
        default=47,
        help="Bit-size of RLWE modulus Q and CKKS bigq",
    )
    parser.add_argument(
        "--scale-thi",
        type=int,
        default=32,
        help="Scaling factor for Hermite trigonometric coefficients",
    )
    parser.add_argument(
        "--fbt-order",
        type=int,
        default=1,
        choices=[1, 2],
        help="Trigonometric Hermite interpolation order",
    )
    parser.add_argument(
        "--bound",
        type=float,
        default=4.0,
        help="Continuous domain bound [-bound, bound] mapped to Z_p",
    )
    parser.add_argument(
        "--level-budget",
        type=int,
        default=3,
        help="Level budget for FBT encoding/decoding (e.g., 3 -> [3, 3])",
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


def build_quantized_lut(activation, p_in, p_out, bound):
    """Discretize continuous activation [-bound, bound] into an integer LUT Z_p_in -> Z_p_out.

    Outputs are mapped to [0, (p_out // 2) - 1] so non-negative activations remain
    within the positive half of the signed modular domain.
    """
    max_pos_out = (p_out // 2) - 1

    def lut_func(x_int):
        signed_x = x_int - p_in if x_int >= (p_in // 2) else x_int
        real_x = (signed_x / (p_in / 2.0)) * bound

        if activation == "sigmoid":
            real_y = 1.0 / (1.0 + math.exp(-real_x))
            quant_y = int(round(real_y * max_pos_out))
        else:
            real_y = max(0.0, min(bound, real_x))
            quant_y = int(round((real_y / bound) * max_pos_out))

        return max(0, min(max_pos_out, quant_y)) % p_out

    return lut_func


def get_hermite_trig_coefficients(func, p_input, order, scale_thi):
    """Compute scaled complex trigonometric Hermite interpolation coefficients.

    Implements Corollary 1 (1st order) and Theorem 2 (2nd order) from
    'General Functional Bootstrapping Using CKKS' (divided by 2 * scale_thi).
    """
    if order not in (1, 2):
        raise ValueError("Only Hermite interpolation orders 1 and 2 are supported.")

    f_vals = [func(l) for l in range(p_input)]
    scale_factor = 2.0 * scale_thi

    if order == 1:
        coeffs = []
        alpha_0 = sum(f_vals) / p_input
        coeffs.append(complex(alpha_0 / scale_factor, 0.0))

        for k in range(1, p_input):
            coeff_sum = sum(
                f_vals[l] * cmath.exp(-2j * math.pi * k * l / p_input)
                for l in range(p_input)
            )
            alpha_k = (2.0 * (p_input - k) / (p_input ** 2)) * coeff_sum
            coeffs.append(alpha_k / scale_factor)
        return coeffs

    # Order 2 (Theorem 2): polynomial degree is 3 * p // 2
    deg = (3 * p_input) // 2
    coeffs = [0j] * (deg + 1)

    coeffs[0] = complex(sum(f_vals) / p_input, 0.0)
    for k in range(1, p_input):
        coeff_sum = sum(
            f_vals[l] * cmath.exp(-2j * math.pi * k * l / p_input)
            for l in range(p_input)
        )
        coeffs[k] = (2.0 * (p_input - k) / (p_input ** 2)) * coeff_sum

    for k in range(1, (p_input // 2) + 1):
        gamma = 1.0 if (p_input % 2 == 0 and k == p_input // 2) else 0.0
        c_k = (2.0 - gamma) * k * (p_input - k) / (p_input ** 3)

        beta_k = c_k * sum(
            f_vals[l] * cmath.exp(-2j * math.pi * k * l / p_input)
            for l in range(p_input)
        )
        delta_k = c_k * sum(
            f_vals[l] * cmath.exp(-2j * math.pi * (p_input + k) * l / p_input)
            for l in range(p_input)
        )
        theta_k = c_k * sum(
            f_vals[l] * cmath.exp(-2j * math.pi * (p_input - k) * l / p_input)
            for l in range(p_input)
        )

        coeffs[k] += beta_k
        coeffs[p_input + k] -= 0.5 * delta_k
        coeffs[p_input - k] -= 0.5 * theta_k

    return [c / scale_factor for c in coeffs]


def eval_hermite_trig_real(x_norm, coeffs, scale_thi):
    """Evaluate the real part of the trigonometric Hermite series at normalized x in [-0.5, 0.5]."""
    total = 0.0
    for k, c in enumerate(coeffs):
        angle = 2.0 * math.pi * k * x_norm
        total += c.real * math.cos(angle) - c.imag * math.sin(angle)
    return total * (2.0 * scale_thi)


def compute_fbt_depth(lvlb, coeff, p_input, order, secret_key_dist):
    """Return the multiplicative depth required by EvalFBT."""
    for cls_name in ("CryptoContext", "FHECKKSRNS"):
        cls = getattr(openfhe, cls_name, None)
        if cls is not None and hasattr(cls, "GetFBTDepth"):
            return cls.GetFBTDepth(lvlb, coeff, p_input, order, secret_key_dist)

    exp_eval_levels = 5 if p_input <= 1024 else 6
    order_extra = 1 if order >= 2 else 0
    lut_levels = exp_eval_levels + (p_input.bit_length() - 1) + 1 + order_extra
    return lvlb[0] + lut_levels + lvlb[1] + 1


def get_required_rotations(num_neurons, block_size):
    """Collect all rotation indices needed for dot-product sums and slot repacking."""
    rotations = set()
    for offset in range(1, block_size):
        rotations.add(offset)
    for n_idx in range(1, num_neurons):
        rotations.add(n_idx * (block_size - 1))
    return sorted(rotations)


def has_native_fbt(cc):
    """Check if the loaded openfhe-python build exposes native EvalFBT bindings."""
    return (
        hasattr(cc, "EvalFBTSetup")
        and hasattr(cc, "EvalFBT")
        and hasattr(openfhe, "SchemeletRLWEMP")
    )


def create_fbt_crypto_context(args):
    """Initialize the CKKS crypto context for Functional Bootstrapping."""
    p_in = 1 << args.p_bits
    p_out = 1 << args.p_bits
    Q = 1 << args.q_bits
    bigq = 1 << args.q_bits
    ring_dim = 1 << args.ring_dim_exp

    lut_func = build_quantized_lut(args.activation, p_in, p_out, args.bound)
    if hasattr(openfhe, "GetHermiteTrigCoefficients"):
        coeff = openfhe.GetHermiteTrigCoefficients(
            lut_func, p_in, args.fbt_order, args.scale_thi
        )
    else:
        coeff = get_hermite_trig_coefficients(
            lut_func, p_in, args.fbt_order, args.scale_thi
        )

    lvlb = [args.level_budget, args.level_budget]
    dnum = 3
    parameters = openfhe.CCParamsCKKSRNS()
    parameters.SetSecurityLevel(openfhe.SecurityLevel.HEStd_NotSet)
    parameters.SetRingDim(ring_dim)
    parameters.SetNumLargeDigits(dnum)
    parameters.SetBatchSize(args.batch_size)

    native_fbt = hasattr(openfhe, "SchemeletRLWEMP")

    if native_fbt:
        flag_sp = args.batch_size <= (ring_dim // 2)
        num_slots_ckks = args.batch_size if flag_sp else (args.batch_size // 2)
        dcrt_bits = bigq.bit_length() - 1
        secret_key_dist = openfhe.SecretKeyDist.SPARSE_ENCAPSULATED
        levels_after_fbt = 3

        fbt_depth = compute_fbt_depth(
            lvlb, coeff, p_in, args.fbt_order, secret_key_dist
        )
        total_depth = levels_after_fbt + fbt_depth

        parameters.SetSecretKeyDist(secret_key_dist)
        parameters.SetScalingModSize(dcrt_bits)
        parameters.SetFirstModSize(dcrt_bits)
        parameters.SetScalingTechnique(openfhe.ScalingTechnique.FIXEDMANUAL)
        parameters.SetBatchSize(num_slots_ckks)
        parameters.SetMultiplicativeDepth(total_depth)
    else:
        flag_sp = True
        num_slots_ckks = args.batch_size
        secret_key_dist = openfhe.SecretKeyDist.UNIFORM_TERNARY
        levels_after_boot = 10
        fheckks_cls = getattr(openfhe, "FHECKKSRNS", openfhe.CryptoContext)
        boot_depth = fheckks_cls.GetBootstrapDepth(lvlb, secret_key_dist)
        fbt_depth = boot_depth
        total_depth = levels_after_boot + boot_depth

        parameters.SetSecretKeyDist(secret_key_dist)
        parameters.SetScalingModSize(args.q_bits)
        parameters.SetFirstModSize(60)
        parameters.SetMultiplicativeDepth(total_depth)

    cc = openfhe.GenCryptoContext(parameters)
    cc.Enable(openfhe.PKESchemeFeature.PKE)
    cc.Enable(openfhe.PKESchemeFeature.KEYSWITCH)
    cc.Enable(openfhe.PKESchemeFeature.LEVELEDSHE)
    cc.Enable(openfhe.PKESchemeFeature.ADVANCEDSHE)
    cc.Enable(openfhe.PKESchemeFeature.FHE)

    keys = cc.KeyGen()

    if has_native_fbt(cc):
        cc.EvalFBTSetup(
            coeff,
            num_slots_ckks,
            p_in,
            p_out,
            bigq,
            keys.publicKey,
            [0, 0],
            lvlb,
            3,
            0,
            args.fbt_order,
        )
        ep = openfhe.SchemeletRLWEMP.GetElementParams(keys.secretKey, total_depth)
        mode = "native_fbt"
    else:
        cc.EvalBootstrapSetup(lvlb, [0, 0], num_slots_ckks)
        ep = None
        mode = "ckks_hermite_lut"

    cc.EvalBootstrapKeyGen(keys.secretKey, num_slots_ckks)
    cc.EvalMultKeyGen(keys.secretKey)

    rot_indices = get_required_rotations(args.neurons, args.block_size)
    cc.EvalRotateKeyGen(keys.secretKey, rot_indices)

    fbt_bundle = {
        "mode": mode,
        "p_in": p_in,
        "p_out": p_out,
        "Q": Q,
        "bigq": bigq,
        "coeff": coeff,
        "ep": ep,
        "lvlb": lvlb,
        "flag_sp": flag_sp,
        "num_slots_ckks": num_slots_ckks,
        "total_depth": total_depth,
        "fbt_depth": fbt_depth,
        "lut_func": lut_func,
    }
    return cc, keys, fbt_bundle


def pack_initial_input(cc, public_key, x_input, num_neurons, block_size, batch_size, fbt_bundle):
    """Replicate the initial input vector across every neuron's SIMD slot block."""
    packed = [0.0] * batch_size
    for n_idx in range(num_neurons):
        for b_idx in range(block_size):
            packed[n_idx * block_size + b_idx] = x_input[b_idx]

    if fbt_bundle["mode"] == "native_fbt":
        ptxt = cc.MakeCKKSPackedPlaintext(
            packed, 1, 0, None, fbt_bundle["num_slots_ckks"]
        )
    else:
        ptxt = cc.MakeCKKSPackedPlaintext(packed)
    return cc.Encrypt(public_key, ptxt)


def eval_linear_layer(cc, ctxt, weights, biases, layer_idx, args, is_fixed_manual):
    """Evaluate encrypted dense linear transformation (weights * x + bias) in CKKS slots."""
    num_neurons = args.neurons
    block_size = args.block_size
    batch_size = args.batch_size
    in_dim = block_size if layer_idx == 1 else num_neurons

    weight_vec = [0.0] * batch_size
    for n_idx in range(num_neurons):
        cyclic_shift = 0 if layer_idx == 1 else n_idx
        for j in range(in_dim):
            src_idx = (j + cyclic_shift) % in_dim
            weight_vec[n_idx * block_size + j] = weights[n_idx][src_idx]

    # 1. Element-wise weight multiplication (1 multiplicative level)
    w_ptxt = cc.MakeCKKSPackedPlaintext(weight_vec)
    prod = cc.EvalMult(ctxt, w_ptxt)
    if is_fixed_manual:
        cc.ModReduceInPlace(prod)

    # 2. Intra-block dot-product accumulation (0 levels)
    acc = prod
    for offset in range(1, in_dim):
        acc = cc.EvalAdd(acc, cc.EvalRotate(prod, offset))

    # 3. Add bias at the leading slot of each neuron block (0 levels)
    bias_vec = [0.0] * batch_size
    for n_idx in range(num_neurons):
        bias_vec[n_idx * block_size] = biases[n_idx]
    return cc.EvalAdd(acc, cc.MakeCKKSPackedPlaintext(bias_vec))


def repack_layer(cc, ctxt, num_neurons, block_size, batch_size, is_fixed_manual):
    """Compact active neuron outputs into cyclic SIMD blocks for the next layer (1 level)."""
    mask = [
        1.0 if (idx < num_neurons * block_size and idx % block_size == 0) else 0.0
        for idx in range(batch_size)
    ]
    masked = cc.EvalMult(ctxt, cc.MakeCKKSPackedPlaintext(mask))
    if is_fixed_manual:
        cc.ModReduceInPlace(masked)

    repacked = masked
    for n_idx in range(1, num_neurons):
        shift = n_idx * (block_size - 1)
        repacked = cc.EvalAdd(repacked, cc.EvalRotate(masked, shift))
    return repacked


def apply_fbt_activation(cc, keys, ctxt, fbt_bundle, args):
    """Apply Functional Bootstrapping (LUT activation + ciphertext refresh)."""
    p_in = fbt_bundle["p_in"]
    p_out = fbt_bundle["p_out"]
    max_pos_out = (p_out // 2) - 1

    if fbt_bundle["mode"] == "native_fbt":
        Q = fbt_bundle["Q"]
        bigq = fbt_bundle["bigq"]
        coeff = fbt_bundle["coeff"]
        ep = fbt_bundle["ep"]
        num_slots_ckks = fbt_bundle["num_slots_ckks"]
        total_depth = fbt_bundle["total_depth"]
        lvlb = fbt_bundle["lvlb"]
        flag_br = lvlb[0] != 1 or lvlb[1] != 1

        # 1. Scale continuous pre-activation [-bound, bound] to RLWE integer range
        scale_to_unit = 0.5 / args.bound
        ctxt_norm = cc.EvalMult(ctxt, scale_to_unit)
        cc.ModReduceInPlace(ctxt_norm)

        # 2. Decode CKKS slots to RLWE polynomial coefficients (study bridge)
        ptxt_bridge = cc.Decrypt(ctxt_norm, keys.secretKey)
        ptxt_bridge.SetLength(args.batch_size)
        real_slots = ptxt_bridge.GetRealPackedValue()

        int_coeffs = []
        for val in real_slots:
            raw_int = int(round(val * p_in))
            clamped_int = max(-(p_in // 2), min((p_in // 2) - 1, raw_int))
            int_coeffs.append(clamped_int % p_in)

        if len(int_coeffs) < args.batch_size:
            int_coeffs.extend([0] * (args.batch_size - len(int_coeffs)))

        ctxt_rlwe = openfhe.SchemeletRLWEMP.EncryptCoeff(
            int_coeffs, Q, p_in, keys.secretKey, ep, flag_br
        )
        ctxt_for_fbt = openfhe.SchemeletRLWEMP.ConvertRLWEToCKKS(
            cc, ctxt_rlwe, keys.publicKey, bigq, num_slots_ckks, total_depth
        )

        # 3. Evaluate Trigonometric Hermite LUT + Refresh via EvalFBT
        ctxt_after_fbt = cc.EvalFBT(
            ctxt_for_fbt,
            coeff,
            p_in.bit_length() - 1,
            ep.GetModulus(),
            args.scale_thi,
            0,
            args.fbt_order,
        )

        # 4. Convert RLWE output back to continuous CKKS slots
        polys = openfhe.SchemeletRLWEMP.ConvertCKKSToRLWE(ctxt_after_fbt, Q)
        computed_ints = openfhe.SchemeletRLWEMP.DecryptCoeff(
            polys, Q, p_out, keys.secretKey, ep, num_slots_ckks, args.batch_size, flag_br
        )

        inv_scale = (
            (1.0 / max_pos_out)
            if args.activation == "sigmoid"
            else (args.bound / max_pos_out)
        )
        continuous_vals = [float(v) * inv_scale for v in computed_ints[: args.batch_size]]
        ptxt_out = cc.MakeCKKSPackedPlaintext(
            continuous_vals, 1, 0, None, num_slots_ckks
        )
        return cc.Encrypt(keys.publicKey, ptxt_out)

    # Fallback mode
    ctxt_boot = cc.EvalBootstrap(ctxt)
    coeff = fbt_bundle["coeff"]
    scale_thi = args.scale_thi
    inv_scale = (
        (1.0 / max_pos_out)
        if args.activation == "sigmoid"
        else (args.bound / max_pos_out)
    )
    return cc.EvalChebyshevFunction(
        lambda z: eval_hermite_trig_real((z / args.bound) * 0.5, coeff, scale_thi) * inv_scale,
        ctxt_boot,
        -args.bound,
        args.bound,
        15,
    )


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
    out_csv = os.path.join(
        args.output_dir,
        f"bench_fbt_L{args.layers}_N{args.neurons}_"
        f"{args.activation}_p{args.p_bits}_ord{args.fbt_order}_"
        f"b{args.level_budget}_q{args.q_bits}_ring{args.ring_dim_exp}.csv",
    )

    print(
        f"=== FBT CKKS Benchmark | Layers: {args.layers} | Neurons: {args.neurons} | "
        f"Activation: {args.activation} | p_bits: {args.p_bits} | Order: {args.fbt_order} | "
        f"Bound: [-{args.bound}, {args.bound}] | RingDim: 2^{args.ring_dim_exp} ==="
    )

    # Setup CKKS/RLWE context and cryptographic keys
    t_setup = time.time()
    cc, keys, fbt_bundle = create_fbt_crypto_context(args)
    setup_time = time.time() - t_setup
    is_fixed_manual = fbt_bundle["mode"] == "native_fbt"

    # Maximum parallel inferences supported per ciphertext batch
    parallel_inferences = max(1, args.batch_size // (args.neurons * args.block_size))

    print(
        f"Setup + KeyGen completed in {setup_time:.2f}s | Mode: {fbt_bundle['mode']} | "
        f"Total Depth: {fbt_bundle['total_depth']} | Parallel Samples: {parallel_inferences}\n"
    )

    # Generate network parameters and encrypt input
    x_input, layers, expected_per_layer = generate_network(
        args.layers, args.neurons, args.block_size, args.seed, args.activation
    )
    ctxt = pack_initial_input(
        cc, keys.publicKey, x_input, args.neurons, args.block_size, args.batch_size, fbt_bundle
    )

    rows = []
    for idx, (weights, biases) in enumerate(layers, start=1):
        # 1. Linear transformation
        t0 = time.time()
        z_ctxt = eval_linear_layer(
            cc, ctxt, weights, biases, idx, args, is_fixed_manual
        )
        layer_time = time.time() - t0
        level_before_boot = z_ctxt.GetLevel()

        # 2. Functional Bootstrapping (evaluates activation LUT + refreshes levels)
        tf0 = time.time()
        ctxt = apply_fbt_activation(cc, keys, z_ctxt, fbt_bundle, args)
        fbt_time = time.time() - tf0
        level_after_boot = ctxt.GetLevel()

        # Measure error after activation against clear-text reference
        max_err, mae, mse = inspect_layer(
            cc, keys, ctxt, expected_per_layer[idx - 1], args.neurons, args.block_size
        )

        # 3. Repack active neuron outputs for the next layer
        repack_time = 0.0
        if idx < args.layers:
            tr0 = time.time()
            ctxt = repack_layer(
                cc, ctxt, args.neurons, args.block_size, args.batch_size, is_fixed_manual
            )
            repack_time = time.time() - tr0

        total_step_time = layer_time + repack_time + fbt_time
        amortized_step_ms = (total_step_time / parallel_inferences) * 1000.0

        print(
            f"[Layer {idx:2d}/{args.layers}] "
            f"Level: {level_before_boot:2d} -> {level_after_boot:2d} | "
            f"MaxErr: {max_err:.2e} | MAE: {mae:.2e} | MSE: {mse:.2e} | "
            f"Linear: {layer_time:.2f}s | FBT: {fbt_time:.2f}s | Repack: {repack_time:.2f}s | "
            f"Total: {total_step_time:.2f}s (Amtz: {amortized_step_ms:.2f}ms)"
        )

        rows.append(
            {
                "method": "fbt",
                "layer": idx,
                "activation": args.activation,
                "neurons": args.neurons,
                "block_size": args.block_size,
                "batch_size": args.batch_size,
                "ring_dim_exp": args.ring_dim_exp,
                "security_level": "HEStd_NotSet",
                "relu_degree": "N/A",
                "p_bits": args.p_bits,
                "fbt_order": args.fbt_order,
                "bound": args.bound,
                "level_budget": args.level_budget,
                "scaling_mod_size": args.q_bits,
                "level_before_boot": level_before_boot,
                "level_after_boot": level_after_boot,
                "did_bootstrap": True,
                "max_abs_err": max_err,
                "mae": mae,
                "mse": mse,
                "setup_time_s": round(setup_time, 4),
                "layer_time_s": round(layer_time, 4),
                "repack_time_s": round(repack_time, 4),
                "boot_time_s": round(fbt_time, 4),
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