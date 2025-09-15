from settings import *
from tqdm import tqdm
from eval import *
from datetime import datetime
import torch
import csv

def normalize_depth(depth, eps=1e-6):
    min_depth = depth.amin(dim=(2, 3), keepdim=True)
    max_depth = depth.amax(dim=(2, 3), keepdim=True)
        
    return (depth - min_depth) / (max_depth - min_depth + eps)

def train_model(model, dataloader, optimizer, loss_function, start_epoch, val_loader, val_dataset):
    run_epoch = 0
    # print(loss_function[0]._get_name())
    
    for epoch in tqdm(range(start_epoch, start_epoch+args.epochs), desc= "Epoch"):
        model.train()
        train_loss = 0
        run_epoch = epoch+1
        val_loss = [0,0]
        epoch_loss = 0
        
        batch_bar = tqdm(dataloader, desc=f"Batches", leave=False)
        for i, (target, value) in enumerate(dataloader):
            target, value = target.to(device=DEVICE), value.to(device=DEVICE)
            optimizer.zero_grad()
            pred = model(target)
            pred = normalize_depth(pred)
            loss = loss_function[0](pred, value)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            batch_bar.update(1)
            batch_bar.set_postfix(loss=loss.item())
        
        batch_bar.close()
        epoch_loss = epoch_loss/len(dataloader)
        tqdm.write(f"Epoch {run_epoch} train loss: {epoch_loss}")
        
        if(run_epoch%2 == 0):
            val_loss = evaluate(model, val_loader, optimizer)
            tqdm.write(f"Epoch {run_epoch} val loss: {val_loss}")

        if(run_epoch%10 == 0):
            model_path = "model_saves/{}/e{}_{}_{}.pth.tar".format(datetime.now().strftime("%d-%m-%y"), run_epoch, {loss_func._get_name() for loss_func in loss_function}, model.activation._get_name())
            torch.save({"epoch":run_epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, model_path)
        
        with open('Epoch,Loss.csv', mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([run_epoch, epoch_loss, val_loss[0], val_loss[1]])

    return run_epoch

    