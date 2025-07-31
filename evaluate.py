import torch
from torch import nn as nn
from sklearn import metrics
from utils import save_json, format_time

import time
import numpy as np
from tqdm import tqdm

def evaluation(model, dataloader, epoch, logger, device, val=True, save=False, save_path=None, pre_fuse=False):
    """
    pre_fuse: Whether to pre-fuse ID tokens and image tokens
    """
    logger.info("")
    logger.info("Running Validation..." if val else "Running Test...")
    t0 = time.time()
    model.eval()

    total_pred = np.array([], dtype=int)
    total_gold = np.array([], dtype=int)

    for batch in tqdm(dataloader, desc="Evaluating" if val else "Testing"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        id_input_ids = batch['id_input_ids'].to(device)
        id_attention_mask = batch['id_attention_mask'].to(device)
        vit_image = batch['vit_pixel_value'].to(device)
        labels = batch['labels'].to(device)

        with torch.no_grad():
            if pre_fuse:
                logits = model(input_ids, attention_mask, id_input_ids, id_attention_mask, vit_image)
            else:
                logits = model(input_ids, attention_mask, vit_image)
            predict = torch.argmax(logits.cpu().detach(), dim=-1)

            total_gold = np.append(total_gold, labels.cpu())
            total_pred = np.append(total_pred, predict)

    macro_accuracy = round(metrics.accuracy_score(total_gold, total_pred) * 100, 2)
    macro_precision = round(metrics.precision_score(total_gold, total_pred, average='macro') * 100, 2)
    macro_recall = round(metrics.recall_score(total_gold, total_pred, average='macro') * 100, 2)
    macro_f1 = round(metrics.f1_score(total_gold, total_pred, average='macro') * 100, 2)
    record = {
        'epoch': epoch + 1,
        'acc': macro_accuracy,
        'precision': macro_precision,
        'recall': macro_recall,
        'f1': macro_f1
    }
    logger.info("")
    for key in record.keys():
        logger.info(f"  {key} = {str(record[key])}")
    logger.info("")

    if save:
        saved_list = [[int(i), int(j)] for i, j in zip(total_pred, total_gold)]
        save_json(save_path, saved_list)

    validation_time = format_time(time.time() - t0)

    logger.info("  Validation took: {:}".format(validation_time))

    return record