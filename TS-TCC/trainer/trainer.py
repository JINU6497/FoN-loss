import os
import sys

sys.path.append("..")
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.loss import NTXentLoss
from models.soft_losses import softclt_aux_loss


def Trainer(model, temporal_contr_model, model_optimizer, temp_cont_optimizer, 
            train_dl, valid_dl, test_dl, device, logger, config, 
            experiment_log_dir, training_mode, clustering, soft=None):
    """TS-TCC Training with FoN loss. soft: None or dict(soft_labels=(N,N) tensor|None, tau_temp, lambda_, lambda_aux)
    enabling the SoftCLT auxiliary loss (official CA-TCC form) in self-supervised training."""
    logger.debug("Training started ....")

    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(model_optimizer, 'min')

    for epoch in range(1, config.num_epoch + 1):
        train_loss, train_acc = model_train(
            model, temporal_contr_model, 
            model_optimizer, temp_cont_optimizer, 
            criterion, train_dl, config, device, training_mode, clustering, soft
        )
        valid_loss, valid_acc, _, _ = model_evaluate(
            model, temporal_contr_model, valid_dl, device, training_mode
        )
        
        if training_mode != 'self_supervised':
            scheduler.step(valid_loss)

        logger.debug(f'\nEpoch : {epoch}\n'
                     f'Train Loss     : {train_loss:.4f}\t | \tTrain Accuracy     : {train_acc:2.4f}\n'
                     f'Valid Loss     : {valid_loss:.4f}\t | \tValid Accuracy     : {valid_acc:2.4f}')

    os.makedirs(os.path.join(experiment_log_dir, "saved_models"), exist_ok=True)
    chkpoint = {
        'model_state_dict': model.state_dict(), 
        'temporal_contr_model_state_dict': temporal_contr_model.state_dict()
    }
    torch.save(chkpoint, os.path.join(experiment_log_dir, "saved_models", f'ckp_last.pt'))

    if training_mode != "self_supervised":
        logger.debug('\nEvaluate on the Test set:')
        test_loss, test_acc, _, _ = model_evaluate(
            model, temporal_contr_model, test_dl, device, training_mode
        )
        logger.debug(f'Test loss      :{test_loss:0.4f}\t | Test Accuracy      : {test_acc:0.4f}')

    logger.debug("\n################## Training is Done! #########################")


def model_train(model, temporal_contr_model, model_optimizer, temp_cont_optimizer, 
                criterion, train_loader, config, device, training_mode, clustering, soft=None):
    total_loss = []
    total_acc = []
    model.train()
    temporal_contr_model.train()
    
    use_soft = soft is not None and training_mode == "self_supervised"
    for batch_idx, batch in enumerate(train_loader):
        data, labels, aug1, aug2, loss_weight_matrix = batch[:5]
        idx = batch[5] if len(batch) > 5 else None
        data = data.float().to(device, non_blocking=True)
        labels = labels.long().to(device, non_blocking=True)
        aug1 = aug1.float().to(device, non_blocking=True)
        aug2 = aug2.float().to(device, non_blocking=True)
        loss_weight_matrix = loss_weight_matrix.float().to(device, non_blocking=True)
        
        # the last channel holds the cluster labels
        if data.shape[1] != 1:
            cluster_labels = data[:, -1, :].to(device, non_blocking=True)
        else:
            cluster_labels = 0
        
        # Optimizer reset
        model_optimizer.zero_grad()
        temp_cont_optimizer.zero_grad()
        
        if training_mode == "self_supervised":
            # Forward pass
            if use_soft:
                predictions1, features1, blocks1 = model(aug1, return_blocks=True)
                predictions2, features2, blocks2 = model(aug2, return_blocks=True)
            else:
                predictions1, features1 = model(aug1)
                predictions2, features2 = model(aug2)
            
            # Normalize projection features
            features1 = F.normalize(features1, dim=1)
            features2 = F.normalize(features2, dim=1)

            # Temporal Contrasting with FoN
            temp_cont_loss1, temp_cont_lstm_feat1 = temporal_contr_model(
                features1, features2, cluster_labels, loss_weight_matrix, clustering
            )
            temp_cont_loss2, temp_cont_lstm_feat2 = temporal_contr_model(
                features2, features1, cluster_labels, loss_weight_matrix, clustering
            )

            zis = temp_cont_lstm_feat1 
            zjs = temp_cont_lstm_feat2 
            
            # Compute loss
            lambda1 = 1
            lambda2 = 0.7
            nt_xent_criterion = NTXentLoss(
                device, config.batch_size, 
                config.Context_Cont.temperature,
                config.Context_Cont.use_cosine_similarity
            )
            loss = (temp_cont_loss1 + temp_cont_loss2) * lambda1 + nt_xent_criterion(zis, zjs) * lambda2
            if use_soft:
                sl = None
                if soft['soft_labels'] is not None:
                    ii = idx.to(soft['soft_labels'].device)
                    sl = soft['soft_labels'][ii][:, ii]
                loss = loss + soft['lambda_aux'] * softclt_aux_loss(blocks1, blocks2, sl, soft['tau_temp'], soft['lambda_'])
            
        else:  # Supervised training or fine-tuning
            output = model(data)
            predictions, features = output
            loss = criterion(predictions, labels)
            total_acc.append(labels.eq(predictions.detach().argmax(dim=1)).float().mean())

        total_loss.append(loss.item())
        loss.backward()
        model_optimizer.step()
        temp_cont_optimizer.step()

    total_loss = torch.tensor(total_loss).mean()
    total_acc = 0 if training_mode == "self_supervised" else torch.tensor(total_acc).mean()
    
    return total_loss, total_acc


def model_evaluate(model, temporal_contr_model, test_dl, device, training_mode):
    model.eval()
    temporal_contr_model.eval()

    total_loss = []
    total_acc = []
    criterion = nn.CrossEntropyLoss()
    outs = np.array([])
    trgs = np.array([])

    with torch.no_grad():
        for data, labels, _, _, _ in test_dl:
            data = data.float().to(device, non_blocking=True)
            labels = labels.long().to(device, non_blocking=True)

            if training_mode != "self_supervised":
                output = model(data)
                predictions, features = output
                loss = criterion(predictions, labels)
                total_acc.append(labels.eq(predictions.detach().argmax(dim=1)).float().mean())
                total_loss.append(loss.item())

                pred = predictions.max(1, keepdim=True)[1]
                outs = np.append(outs, pred.cpu().numpy())
                trgs = np.append(trgs, labels.data.cpu().numpy())

    if training_mode != "self_supervised":
        total_loss = torch.tensor(total_loss).mean()
        total_acc = torch.tensor(total_acc).mean()
        return total_loss, total_acc, outs, trgs
    else:
        return 0, 0, [], []