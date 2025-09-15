from settings import *
from tqdm import tqdm
import matplotlib.pyplot as plt
import torch
import os
import torch.nn as nn
import random

def normalize_depth(depth, eps=1e-6):
    min_depth = depth.amin(dim=(2, 3), keepdim=True)
    max_depth = depth.amax(dim=(2, 3), keepdim=True)
        
    return (depth - min_depth) / (max_depth - min_depth + eps)

def abs_rel(pred, gt, eps=1e-6):
    valid = gt > 0
    diff  = torch.abs(pred - gt) / (gt + eps)
    return diff[valid].mean()

def delta1(pred, gt, thresh=1.25, eps=1e-6):
    valid = gt > 0
    ratio = torch.max(pred/(gt+eps), gt/(pred+eps))
    return (ratio[valid] < thresh).float().mean()

def evaluate(model, dataloader, optimizer):
    model.eval()
    abs_loss = 0    
    d1_loss = 0 

    batch_bar = tqdm(dataloader, desc=f"Batches", leave=False)
    with torch.no_grad():
        for i, (target, value) in enumerate(dataloader):
            target, value = target.to(device=DEVICE), value.to(device=DEVICE)
            pred = model(target)
            pred = normalize_depth(pred)
            abs_score = abs_rel(pred, value)
            abs_loss += abs_score.item()

            d1_score = delta1(pred, value)
            d1_loss += d1_score.item()

            batch_bar.update(1)
            # batch_bar.set_postfix(loss=loss.item())

    return [(abs_loss/ len(dataloader)), (d1_loss/ len(dataloader))]

def infer(dataset, model):
    fig, ax = plt.subplots(4, 3, figsize= (12, 15))
    fig.tight_layout(pad = 0)

    idx = [30, 40, 45, 72, 89, 120, 300, 350, 450]
    L = []
    for _ in range(4):
        num = random.randint(0, len(dataset)) # create random num and append
        L.append(num)

    ax[0, 0].set_title("Original")
    ax[0, 1].set_title("Ground Truth")
    ax[0, 2].set_title("Predicted")
    # plt.tight_layout()

    for i in range(len(L)):
        ax[i, 0].axis('off')
        ax[i, 1].axis('off')
        ax[i, 2].axis('off')
        ax[i, 0].imshow(dataset[L[i]][0].permute(1,2,0))
        ax[i, 1].imshow(dataset[L[i]][1].permute(1,2,0))

        with torch.no_grad():
            pred = model(dataset[L[i]][0].unsqueeze(0).cuda())
            ax[i, 2].imshow(pred.squeeze().cpu())
        
    if not os.path.exists(f"./outputs/{args.eval}"):
        os.makedirs(f"./outputs/{args.eval}")
    fig.savefig(os.path.join(f"./outputs/{args.eval}", f"val_sample.png"))
    plt.close(fig)