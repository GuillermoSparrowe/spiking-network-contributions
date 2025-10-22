import matplotlib.pyplot as plt
import torch
import os

def plot_inhibitory_weights_histogram(net, iteration=None, save_path=None, epoch=None):
    # Get weights from network
    weights_list = net.get_weight("wta", "output")
    if len(weights_list) == 0:
        print("No weights found for wta → output.")
        return

    # Assume only one connection
    weights = weights_list[0].detach().cpu().numpy().flatten()

    # Create histogram
    plt.figure(figsize=(8, 6))
    plt.hist(weights, bins=50, color='gray')
    title = "Histogram of weights (wta → output)"
    if epoch is not None:
        title += f" - Epoch {epoch}"
    if iteration is not None:
        title += f" - Iter {iteration}"
    plt.title(title)
    plt.xlabel("Weight value")
    plt.ylabel("Count")

    # Save or show
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        if epoch is None:
            epoch = 0
        if iteration is None:
            iteration = 0
        filename = f"wta_output_weights_epoch{epoch}_iter{iteration}.png"
        plt.savefig(os.path.join(save_path, filename))
        plt.close()
    else:
        plt.show()
