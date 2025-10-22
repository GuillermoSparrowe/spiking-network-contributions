# -*- coding: utf-8 -*-

# Usage:
#     python ltpi_batch.py                 # runs the full batch mode
#     python ltpi_batch.py --single ...    # internal use only 


import sys
import json
import subprocess
import argparse

# ---------------------------
# LTPi test configuration
# ---------------------------
LTPI_PARAM_LIST = [
    
    {
        "window": 90.0,
        "learning rate Increase": 0.02,
        "learning rate Decrease": 0.01,
        "max value": 16,
        "min value": 7.0,
        "threshold1": 40.0,
        "thresholdUp": -45.0,
        "thresholdDown": -50.0,
        "w1": 0.5,
        "w2": 10.0,
        "a": 1.0,
        "seed": 311,
    },
    {
        "window": 90.0,
        "learning rate Increase": 0.02,
        "learning rate Decrease": 0.01,
        "max value": 16,
        "min value": 7.0,
        "threshold1": 40.0,
        "thresholdUp": -50.0,
        "thresholdDown": -60.0,
        "w1": 0.5,
        "w2": 10.0,
        "a": 1.0,
        "seed": 309,
    }
   
    
]

BASE_EPOCH = 310
START_SIM_CASE = 7020
PYTHON_EXE = sys.executable  # usa el mismo intérprete con el que ejecutas este script

# ------------------------------------------------------
# Single mode
# ------------------------------------------------------
def run_single_experiment(base_epoch: int, simulate_case: int, ltpi_params_json: str) -> int:
   
    import gc
    import json
    import matplotlib.pyplot as plt
    import torch
    from Use_network import NetworkBuilder
    from train import train
    from assign_label import assign
    from test import run_test

    try:
        ltpi_params = json.loads(ltpi_params_json)

        print(f"\nExperiment {simulate_case} | params: {ltpi_params}")
        builder = NetworkBuilder(epoch=base_epoch, simulate_case=simulate_case, ltpiTest=ltpi_params, use_gabor = True)

        net, dataloader_dict, data_path = builder.create_experiment()
        train(net, dataloader_dict, data_path)
        assignments, proportions = assign(net, dataloader_dict, data_path)
        accuracy = run_test(net, dataloader_dict, assignments, proportions, data_path)

        builder.save_to_memo(accuracy)
        print(f"Experiment {simulate_case} | accuracy: {accuracy:.2f}")
        return 0
    except SystemExit as e:
        # Propaga códigos de salida de tus scripts si los usan
        return int(e.code) if isinstance(e.code, int) else 1
    except Exception as e:
        print(f"❌ Error en experimento {simulate_case}: {e}", file=sys.stderr)
        return 1
    finally:
        try:
            plt.close('all')
        except Exception:
            pass
        try:
            if 'torch' in sys.modules and torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()

# -------------------------------------------
# Batch mode
# -------------------------------------------
def run_batch():
    for i, params in enumerate(LTPI_PARAM_LIST):
        sim_case = START_SIM_CASE + i
        cmd = [
            PYTHON_EXE, __file__,
            "--single",
            "--base-epoch", str(params["seed"]),
            "--simulate-case", str(sim_case),
            "--params-json", json.dumps(params)
        ]
        print("\n>> Running:", " ".join(cmd))
    

    print("\nBatch completed.")

# -----------------
# ENTRYPOINT
# -----------------
def main():
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--single", action="store_true", help="Intern mode.")
    parser.add_argument("--base-epoch", type=int, default=BASE_EPOCH)
    parser.add_argument("--simulate-case", type=int, default=START_SIM_CASE)
    parser.add_argument("--params-json", type=str, default="")
    args = parser.parse_args()

    if args.single:
        code = run_single_experiment(args.base_epoch, args.simulate_case, args.params_json)
        sys.exit(code)
    else:
        run_batch()

if __name__ == "__main__":
    main()