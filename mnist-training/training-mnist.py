import math
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class StandardMLP(nn.Module):
    def __init__(self, layer_dims=(784, 128, 64, 10)):
        super().__init__()
        self.layer_dims = list(layer_dims)
        layers = []
        for i in range(len(layer_dims) - 1):
            layers.append(nn.Linear(layer_dims[i], layer_dims[i + 1]))
            # Ativação ReLU padrão nas camadas ocultas; sem ativação na saída (logits)
            if i < len(layer_dims) - 2:
                layers.append(nn.BatchNorm1d(layer_dims[i + 1]))
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # Achata imagem 28x28 -> vetor 784
        return self.net(x)


def extract_and_fold_layers(model: StandardMLP):
    """Extrai camadas Linear e funde BatchNorm1d adjacente em W e b equivalentes."""
    modules = list(model.net.children())
    fused_layers = []
    idx = 0

    while idx < len(modules):
        mod = modules[idx]
        if isinstance(mod, nn.Linear):
            w = mod.weight.detach().cpu().numpy().astype(np.float64)
            b = mod.bias.detach().cpu().numpy().astype(np.float64)

            # Se a próxima camada for BatchNorm1d, funde os parâmetros na Linear
            if idx + 1 < len(modules) and isinstance(modules[idx + 1], nn.BatchNorm1d):
                bn = modules[idx + 1]
                gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
                beta = bn.bias.detach().cpu().numpy().astype(np.float64)
                mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
                var = bn.running_var.detach().cpu().numpy().astype(np.float64)
                scale = gamma / np.sqrt(var + bn.eps)

                w = w * scale[:, None]
                b = (b - mean) * scale + beta
                idx += 2
            else:
                idx += 1

            fused_layers.append((w, b))
        else:
            idx += 1

    return fused_layers


def measure_preactivations(X: np.ndarray, fused_layers: list, target_bound: float = 4.0):
    """Mede o valor máximo de pré-ativação e quantos valores estouram [-target_bound, target_bound]."""
    h = X.copy()
    max_z = 0.0
    overflows = 0
    total_elements = 0

    for i, (w, b) in enumerate(fused_layers):
        z = h @ w.T + b
        max_z = max(max_z, float(np.max(np.abs(z))))
        if i < len(fused_layers) - 1:
            overflows += int(np.sum(np.abs(z) >= target_bound))
            total_elements += z.size
            h = np.maximum(0.0, z)  # ReLU padrão
        else:
            h = z

    return h, max_z, overflows, total_elements


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Pré-processamento padrão do MNIST (média e desvio padrão do dataset)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_ds = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST("./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    # 2. Modelo, otimizador e função de perda padrão (sem penalidade de bound)
    model = StandardMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # 3. Loop de treinamento padrão
    for epoch in range(1, 11):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

    # 4. Avaliação em ponto flutuante e coleta do conjunto de teste
    model.eval()
    all_X, all_y, all_logits = [], [], []
    with torch.no_grad():
        for bx, by in test_loader:
            logits = model(bx.to(device))
            all_X.append(bx.view(bx.size(0), -1).numpy().astype(np.float64))
            all_y.append(by.numpy().astype(np.int64))
            all_logits.append(logits.cpu().numpy().astype(np.float64))

    X_test = np.concatenate(all_X, axis=0)
    y_test = np.concatenate(all_y, axis=0)
    logits_test = np.concatenate(all_logits, axis=0)
    float_acc = float(np.mean(np.argmax(logits_test, axis=1) == y_test))

    # 5. Extrai pesos fundidos e verifica o intervalo real das pré-ativações
    fused_layers = extract_and_fold_layers(model)
    _, max_z, overflows, total_acts = measure_preactivations(X_test, fused_layers, target_bound=4.0)
    natural_bound = math.ceil(max_z * 1.1 * 2) / 2.0

    print(f"Acurácia Padrão (Float32)           : {float_acc * 100:.2f}%")
    print(f"Max |pré-ativação| observada        : {max_z:.4f}")
    print(f"Estouros se usar --bound 4.0        : {overflows}/{total_acts} ({(overflows / total_acts) * 100:.2f}%)")
    print(f"Bound mínimo para evitar wrap-around: {natural_bound}")

    # 6. Salva o .npz no mesmo formato esperado pelos scripts OpenFHE
    n_exp = 256
    export_dict = {
        "dataset": np.array("mnist_standard"),
        "image_size": np.array(28, dtype=np.int64),
        "layer_dims": np.array(model.layer_dims, dtype=np.int64),
        "activation": np.array("relu"),
        "target_bound": np.array(4.0, dtype=np.float64),
        "recommended_bound": np.array(natural_bound, dtype=np.float64),
        "float_test_acc": np.array(float_acc, dtype=np.float64),
        "X_test": X_test[:n_exp],
        "y_test": y_test[:n_exp],
        "expected_logits_float": logits_test[:n_exp],
    }
    for idx, (w_f, b_f) in enumerate(fused_layers):
        export_dict[f"W_{idx}"] = w_f
        export_dict[f"b_{idx}"] = b_f

    os.makedirs("models", exist_ok=True)
    out_path = "models/mnist_standard_weights.npz"
    np.savez(out_path, **export_dict)
    print(f"Arquivo exportado com sucesso: {out_path}")


if __name__ == "__main__":
    main()