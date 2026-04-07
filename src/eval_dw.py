from collections import OrderedDict
import re
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from tqdm.notebook import tqdm

from eval import get_run_metrics, read_run_dir, get_model_from_run
from plot_utils import basic_plot, collect_results, relevant_model_names

# run_dir = "../models"
run_dir = "/nfs/turbo/coe-hunseok/daewonchae/icl/models"
df = read_run_dir(run_dir)


# task = "linear_regression"
# task = "sparse_linear_regression"
# task = "decision_tree"
# task = "relu_2nn_regression"
# task = "sigmoid_2nn_regression"
task = "quadratic_regression"


output_dir = f"../plots/{task}"
os.makedirs(output_dir, exist_ok=True)

# run_id = "b3bc202e-ee03-477a-bf70-d15e4d92e422"  # linear regression
# run_id = "f74231d5-6f73-40cb-91c2-01653214e70c" # sparse linear regression
# run_id = "6c556c24-43a7-45d5-80ba-07aa48d032ba"  # relu 2nn regression
# run_id = "b2282cbd-48a1-46d6-92da-d737967444df"  # signmoid 2nn regression
run_id = "9381b1ce-8ced-455c-bce6-d44377346b22"  # quadratic regression
run_path = os.path.join(run_dir, task, run_id)
recompute_metrics = False

if recompute_metrics:
    get_run_metrics(run_path)  # these are normally precomputed at the end of training
    
    
def valid_row(r):
    return r.task == task and r.run_id == run_id

metrics = collect_results(run_dir, df, valid_row=valid_row)
_, conf = get_model_from_run(run_path, only_conf=True)
n_dims = conf.model.n_dims

models = relevant_model_names[task]
basic_plot(metrics["standard"], models=models)
plt.tight_layout()
plt.savefig(f"{output_dir}/{task}_standard.png", dpi=300)


# plot any OOD metrics
for name, metric in metrics.items():
    if name == "standard": continue
   
    if "scale" in name:
        scale = float(name.split("=")[-1])**2
    else:
        scale = 1.0

    trivial = 1.0 if "noisy" not in name else (1+1/n_dims)
    fig, ax = basic_plot(metric, models=models, trivial=trivial * scale)
    ax.set_title(name)
    
    if "ortho" in name:
        ax.set_xlim(-1, n_dims - 1)
    ax.set_ylim(-.1 * scale, 1.5 * scale)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/{task}_{name}.png", dpi=300)