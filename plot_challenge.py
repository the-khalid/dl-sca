import argparse
import os
import sys
import random
import time
from copy import deepcopy
from matplotlib import pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import transforms
from src.dataloader import ToTensor_trace, Custom_Dataset
from src.net import create_hyperparameter_space, MLP, CNN
from src.trainer import trainer
from src.utils import perform_attacks, NTGE_fn

total_num_models = 100
dataset = "F_traces"
model_type = "cnn" #mlp, cnn
leakage = "ID" #ID, HW
num_epochs = 50
nb_traces_attacks = 100000

root = "./Results/"
save_root = root+dataset+"_"+model_type+ "_" +leakage+"/"
model_root = save_root+"models/"
print("root:", root)
print("save_time_path:", save_root)
if not os.path.exists(root):
    os.mkdir(root)
if not os.path.exists(save_root):
    os.mkdir(save_root)
if not os.path.exists(model_root):
    os.mkdir(model_root)
    
best_model = -1
best_NTGE =  np.inf
best_GE = 256
    
fig, ax = plt.subplots(figsize=(15, 9))
ax.tick_params(axis='both', which='major', labelsize=15)
ax.tick_params(axis='both', which='minor', labelsize=15)
ax.set_xlabel('No of Traces', fontsize=20)
ax.set_ylabel('GE', fontsize=20)
for num_models in range(total_num_models):
    result = np.load(model_root + "/result_" +str(num_models ) +".npy", allow_pickle=True).item() 
    NTGE = result["NTGE"]
    GE = result["GE"]

    if num_models == 0 or (not np.isinf(NTGE)) or NTGE < best_NTGE:
        best_model = num_models
        best_idx = num_models
        best_NTGE = NTGE
    if GE[-1]< best_GE:
        best_GE = GE[-1]
        best_model = num_models
        best_idx = num_models
    ax.plot(GE, linewidth=2)
plt.savefig("GE_analyze_" + dataset  + "_" + str(nb_traces_attacks) + "_all.png")
    
fig, ax = plt.subplots(figsize=(15, 9))
ax.tick_params(axis='both', which='major', labelsize=15)
ax.tick_params(axis='both', which='minor', labelsize=15)
ax.set_xlabel('No of Traces', fontsize=20)
ax.set_ylabel('GE', fontsize=20)
result = np.load(model_root + "/result_" +str(best_idx) +".npy", allow_pickle=True).item() 
NTGE = result["NTGE"]
GE = result["GE"]
ax.plot(GE, linewidth=2)
plt.savefig("GE_analyze_" + dataset + "_" + str(nb_traces_attacks) + ".png")

print("best_model: ", best_model )
print("best_NTGE: ", best_NTGE )
print("best_GE: ", best_GE )
print("-----"*10)
    
plt.show()