from datetime import datetime
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch.utils.data as data
import torch.optim as optim
import torch.nn as nn
from eval import *
from settings import *
from piqa import SSIM

from dataset.dataloader import NYUDataLoader
from model import Model
from train import train_model

class MaskedberHuLoss(nn.Module):
    def __init__(self):
        super(MaskedberHuLoss, self).__init__()

    def forward(self, pred, target):
        assert pred.dim() == target.dim(), "inconsistent dimensions"
        valid_mask = (target > 0).detach()
        diff=target-pred
        diff=diff[valid_mask]
        c = 0.2 * diff.abs().max()
        l1=diff.abs().mean()
        l2=(diff ** 2).mean()
        if l1 > c:
            return (l2+c**2)/(2*c)
        else:
            return l1

class SSIMLoss(SSIM):
    def forward(self, x, y):
        return 1. - super().forward(x, y)

def main(args):
    print("Running on: ", DEVICE)
    transform = transforms.ToTensor()

    dataset = NYUDataLoader(dir='/scratch/ssubbar8/Depth Estimation', transform=transform)
    # dataset = NYUDataLoader(dir='dataset', transform=transform)
    train_loader = DataLoader(dataset=dataset, batch_size=64, shuffle=True, pin_memory=True, num_workers=1)

    val_dataset = NYUDataLoader(dir='dataset', transform=transform, split="val")
    val_loader = DataLoader(dataset=val_dataset, batch_size=4, shuffle=True)    # , **{"value_range":1.0}
    model = Model().to(device=DEVICE)
    optimizer = optim.Adam(model.parameters(),lr=1e-4, weight_decay=1e-5)
    loss_functions = [SSIMLoss(n_channels=1, ).to(device=DEVICE)] # , nn.L1Loss().to(device=DEVICE)
    # loss_functions = [MaskedberHuLoss().to(device=DEVICE)]
    
    epoch = 0

    if(args.eval):
        print(args.eval)
        checkpoint = torch.load("./model_saves/{}".format(args.eval), weights_only=True)
        epoch = checkpoint['epoch']
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        # infer(val_dataset, model)
        print(evaluate(model, val_loader, optimizer))
        return

    if(args.resume):
        checkpoint = torch.load("./model_saves/{}".format(args.resume), weights_only=True)
        epoch = checkpoint['epoch']
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
             
    run_epoch = train_model(model, train_loader, optimizer, loss_functions, epoch, val_loader, val_dataset)

    # model_path = "{}/model_saves/{}_e{}_{}_{}_v2.pth.tar".format(datetime.now().strftime("%d-%m-%y"), run_epoch, {loss_func._get_name() for loss_func in loss_functions}, model.activation._get_name())
    # torch.save({"epoch":run_epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, model_path)

if __name__ == '__main__':

    main(args)