import matplotlib.pyplot as plt
import torch
import os
import numpy as np

def plot_weight_matrix(net, epoch=None, iter=None, save_path=None, title="Inhibitory → Output Weights"):
    weights = net.get_weight("wta", "output")[0]

    if isinstance(weights, torch.Tensor):
        weights = weights.detach().cpu()

    # Convertir a matriz cuadrada N×N desde cualquier forma (2D/3D/4D…)
    if weights.ndim == 2:
        # Si ya es 2D, comprobamos que sea cuadrada; si no, la reacomodamos si es posible
        h, w = weights.shape
        if h != w:
            total = h * w
            side = int(round(total ** 0.5))
            if side * side != total:
                raise RuntimeError(f"Los pesos 2D no forman un cuadrado perfecto: shape=({h},{w}) ⇒ total={total}.")
            weights = weights.reshape(side, side)
    else:
        # Aplanamos y reconstruimos como N×N usando el total de elementos
        total = int(np.prod(weights.shape))
        side = int(round(total ** 0.5))
        if side * side != total:
            raise RuntimeError(f"El número total de elementos ({total}) no es un cuadrado perfecto. Shape original: {tuple(weights.shape)}.")
        weights = weights.reshape(side, side)

    weights_np = weights.numpy()

    # Excluir la diagonal
    if weights_np.shape[0] > 1:
        weights_no_diag = weights_np[~np.eye(weights_np.shape[0], dtype=bool)]
        w_min = weights_no_diag.min()
        w_max = weights_no_diag.max()
    else:
        # Caso degenerado 1×1
        w_min = w_max = float(weights_np[0, 0])

    # Crear visualización
    plt.figure(figsize=(6, 6))
    plt.imshow(weights_np, cmap="viridis", interpolation="nearest", vmin=7, vmax=13)
    plt.colorbar(label="Weight value")

    # Título multilínea con 3 decimales
    line1 = f"{title}"
    line2 = ""
    if epoch is not None:
        line2 += f"Epoch {epoch} "
    if iter is not None:
        line2 += f"Iter {iter} "
    line2 += f"[min excl. diag: {w_min:.3f}, max: {w_max:.3f}]"

    plt.title(f"{line1}\n{line2}", pad=22, fontsize=10)
    plt.xlabel("Output neuron (post)")
    plt.ylabel("Inhibitory neuron (pre)")
    plt.subplots_adjust(top=0.78)

    if save_path:
        os.makedirs(save_path, exist_ok=True)
        filename = f"wta_output_weights_matrix_epoch{epoch}_iter{iter}.png" if epoch is not None else "wta_output_weights_matrix.png"
        plt.savefig(os.path.join(save_path, filename))
        plt.close()
    else:
        plt.show()






