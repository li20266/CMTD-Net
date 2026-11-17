from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef, roc_auc_score
import torch
import numpy as np
import os


def evalute(y_true, logits):
    if torch.is_tensor(y_true):
        y_true = y_true.cpu().numpy()
    if torch.is_tensor(logits):
        logits = logits.cpu().numpy()
    y_pred = np.argmax(logits, axis=1)
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro')
    recall = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')
    mcc = matthews_corrcoef(y_true, y_pred)
    auc = roc_auc_score(y_true, logits[:, 1])
    return [acc, precision, recall, f1, mcc, auc]


def save_best_model(params, step, f1_stage, results_folder, f1_sub):
    ckpt_path = os.path.join(results_folder, f'epoch_{step}')
    if not os.path.exists(ckpt_path):
        os.makedirs(ckpt_path)
    torch.save(params, os.path.join(ckpt_path,
                                   f'{step}_f1sta_{f1_stage:.2f}_f1sub_{f1_sub:.2f}.pt'))