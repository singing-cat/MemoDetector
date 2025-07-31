import logging, argparse
import torch
from torch import nn as nn
from PIL import ImageFile
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from transformers import ViTModel, XLMRobertaModel, AutoImageProcessor, AutoModel

import time
import random
import numpy as np
import os
from tqdm import tqdm

from dataset import *
from utils import *
from model import *
from evaluate import evaluation

"""
Adjust trained model path here.
"""
trained_model_path = f'trained_models/qwen32B'
NUM_LABELS = 0
language_model = 'xlm-roberta-base'
vision_model = 'google/vit-base-patch16-224'
# swin_model = 'microsoft/swin-base-patch4-window7-224'

ImageFile.LOAD_TRUNCATED_IMAGES = True
LR = 6e-6
EPOCHES = 11
seed = 42
BATCH_SIZE = 32

random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
stream_handler = logging.StreamHandler()
stream_handler.setLevel(logging.INFO)
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)


def train(train_data, val_data, test_data, device, ex_name, pre_fuse: bool, fuse, 
          dataset_name, without_ID, without_TM, without_CIM, without_CA):
    tokenizer = AutoTokenizer.from_pretrained(language_model)
    vit_processor = AutoImageProcessor.from_pretrained(vision_model)
    # swin_processor = AutoImageProcessor.from_pretrained(swin_model)
    bert = AutoModel.from_pretrained(language_model)
    vit = ViTModel.from_pretrained(vision_model)

    if pre_fuse:
        if fuse == "add":
            model = EnhancedVitBertAdd(vit, bert, NUM_LABELS)
        elif fuse == "concat":
            model = EnhancedVitBertConcat(vit, bert, NUM_LABELS)
        elif fuse == "cross_attn":
            model = EnhancedVitBertCrossAttetion(vit, bert, NUM_LABELS)
        elif fuse == "bi_cross_attn":
            model = EnhancedVitBertBiAttetion(vit, bert, NUM_LABELS)
    else:
        if fuse == "concat":
            model = VitBertConcat(vit, bert, NUM_LABELS)
        elif fuse == "cross_attn":
            model = VitBertCrossAttetion(vit, bert, NUM_LABELS)
        elif fuse == "bi_cross_attn":
            model = VitBertBiAttetion(vit, bert, NUM_LABELS)

    train_dataset = MEMEDataset(train_data, vit_processor, tokenizer, dataset_name=dataset_name, usage="train", pre_fuse=pre_fuse,
                                without_ID=without_ID, without_TM=without_TM, without_CIM=without_CIM, without_CA=without_CA)
    val_dataset = MEMEDataset(val_data, vit_processor, tokenizer, dataset_name=dataset_name, usage="val", pre_fuse=pre_fuse,
                                without_ID=without_ID, without_TM=without_TM, without_CIM=without_CIM, without_CA=without_CA)
    test_dataset = MEMEDataset(test_data, vit_processor, tokenizer, dataset_name=dataset_name, usage="test", pre_fuse=pre_fuse,
                                without_ID=without_ID, without_TM=without_TM, without_CIM=without_CIM, without_CA=without_CA)
    
    logger.info('{:>5,} training samples'.format(len(train_dataset)))
    logger.info('{:>5,} validation samples'.format(len(val_dataset)))
    logger.info('{:>5,} test samples'.format(len(test_dataset)))
    best_val_f1_score = {'f1': -1,
                         'recall': -1,
                         'precision': -1}

    train_dataloader = DataLoader(
        train_dataset,
        sampler=RandomSampler(train_dataset),
        batch_size=BATCH_SIZE,
        collate_fn=Collator(tokenizer, vit_processor)
    )
    '''
    batch = next(iter(train_dataloader)) # assume batchsize = 32
    batch: {
        'input_ids': torch.Size([32, 500]),
        'attention_mask': torch.Size([32, 500]),
        'id_input_ids': torch.Size([32, 100]),
        'id_attention_mask': torch.Size([32, 100]),
        'vit_pixel_value': torch.Size([32, 3, 224, 224]),
        'labels': torch.Size([32])
    }
    '''
    # import pdb; pdb.set_trace()
    validation_dataloader = DataLoader(
        val_dataset,
        sampler=SequentialSampler(val_dataset),
        batch_size=BATCH_SIZE,
        collate_fn=Collator(tokenizer, vit_processor)
    )
    test_dataloader = DataLoader(
        test_dataset,
        sampler=SequentialSampler(test_dataset),
        batch_size=BATCH_SIZE,
        collate_fn=Collator(tokenizer, vit_processor)
    )

    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(),
                      lr=LR,
                      eps=1e-8
                      )

    total_steps = len(train_dataloader) * EPOCHES

    scheduler = get_linear_schedule_with_warmup(optimizer,
                                                num_warmup_steps=0,
                                                num_training_steps=total_steps)

    loss_func = torch.nn.CrossEntropyLoss()

    total_t0 = time.time()
    best_count = 0
    for epoch_i in range(0, EPOCHES):
        logger.info("")
        logger.info('======== Epoch {:} / {:} ========'.format(epoch_i + 1, EPOCHES))
        logger.info('Training...')

        t0 = time.time()

        total_train_loss = 0

        model.train()

        for batch in tqdm(train_dataloader, desc="Training"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            id_input_ids = batch['id_input_ids'].to(device)
            id_attention_mask = batch['id_attention_mask'].to(device)
            vit_image = batch['vit_pixel_value'].to(device)
            labels = batch['labels'].to(device)
            '''
            batch = next(iter(train_dataloader)) # assume batchsize = 32
            batch: {
                'input_ids': torch.Size([32, 500]),
                'attention_mask': torch.Size([32, 500]),
                'id_input_ids': torch.Size([32, 100]),
                'id_attention_mask': torch.Size([32, 100]),
                'vit_pixel_value': torch.Size([32, 3, 224, 224]),
                'labels': torch.Size([32])
            }
            '''
            model.zero_grad()
            # import pdb; pdb.set_trace()
            if pre_fuse:
                logits = model(input_ids, attention_mask, id_input_ids, id_attention_mask, vit_image)
            else:
                logits = model(input_ids, attention_mask, vit_image)

            mix_loss = loss_func(logits, labels.long())

            total_train_loss += mix_loss.item()
            mix_loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        avg_train_loss = total_train_loss / len(train_dataloader)

        training_time = format_time(time.time() - t0)

        logger.info("")
        logger.info("  Average training loss: {0:.2f}".format(avg_train_loss))
        logger.info("  Training epoch took: {:}".format(training_time))

        val_f1_score = evaluation(model, validation_dataloader, epoch_i, logger, device, pre_fuse=pre_fuse)
        '''
        val_f1_score = {
            'epoch': epoch + 1,
            'f1': f1,
            'recall': recall,
            'precision': precision,
            'acc': acc,
        }
        '''
        if best_val_f1_score['f1'] < val_f1_score['f1']:
            best_val_f1_score = val_f1_score
            # torch.save(model.state_dict(), trained_model_path)
            best_count = 0
        else:
            best_count += 1
            if best_count > 10:
                logger.info("Early Stop!")
                break
    torch.save(model.state_dict(), trained_model_path)

    model.load_state_dict(torch.load(trained_model_path))
    best_test_f1_score = evaluation(model, test_dataloader, 0, logger, device, val=False, save=True, save_path=f"test_results/qwen32B/{ex_name}.json", pre_fuse=pre_fuse)

    f1_log = {
        'F1_best_val': best_val_f1_score,
        'F1_best_test': best_test_f1_score,
    }
    save_best_F1(f1_log, ex_name)
    logger.info("")
    logger.info("Training complete!")
    for key in f1_log:
        logger.info(f'{key}: {f1_log[key]}')
    logger.info("Total training took {:} (h:mm:ss)".format(format_time(time.time() - total_t0)))
    return f1_log

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # ablation args
    parser.add_argument("--pre_fuse", action="store_true", help="Whether to pre-fuse ID tokens and image tokens.")
    parser.add_argument("--fuse", type=str, required=True, choices=["concat", "cross_attn", "bi_cross_attn", "add"], help="Fuse method.")
    parser.add_argument("--without_ID", action="store_true", help="Do not include image description.")
    parser.add_argument("--without_TM", action="store_true", help="Do not include text description.")
    parser.add_argument("--without_CIM", action="store_true", help="Do not include combined meaning.")
    parser.add_argument("--without_CA", action="store_true", help="Do not include context analysis.")
    # dataset
    parser.add_argument("--dataset", type=str, required=True, choices=["metmeme", "mood", "memotion"])
    # device
    parser.add_argument("--device", type=int, required=True, choices=[0, 1, 2, 3, 4, 5, 6, 7], help="GPU device id.")
    args = parser.parse_args()

    device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    experiment_name = f"_{args.dataset}"
    if args.without_ID:
        experiment_name += "_woID"
    if args.without_TM:
        experiment_name += "_woTM"
    if args.without_CIM:
        experiment_name += "_woCIM"
    if args.without_CA:
        experiment_name += "_woCA"

    if args.dataset == "metmeme":
        NUM_LABELS = 7
        train_data = 'data/MET-MEME/new_train_data_qwen32B.json'
        val_data = 'data/MET-MEME/new_val_data_qwen32B.json'
        test_data = 'data/MET-MEME/new_test_data_qwen32B.json'
    elif args.dataset == "mood":
        NUM_LABELS = 6
        train_data = 'data/mood/new_mood_train_data_qwen32B.json'
        val_data = 'data/mood/new_mood_val_data_qwen32B.json'
        test_data = 'data/mood/new_mood_test_data_qwen32B.json'
    elif args.dataset == "memotion":
        NUM_LABELS = 3
        train_data = 'data/memotion/new_memotion_train_data_qwen32B.json'
        val_data = 'data/memotion/new_memotion_val_data_qwen32B.json'
        test_data = 'data/memotion/new_memotion_test_data_qwen32B.json'
    
    if args.pre_fuse:
        if args.fuse == "add":
            experiment_name = "EnhancedVitBertAdd" + experiment_name
        elif args.fuse == "concat":
            experiment_name = "EnhancedVitBertConcat" + experiment_name
        elif args.fuse == "cross_attn":
            experiment_name = "EnhancedVitBertCrossAttetion" + experiment_name
        elif args.fuse == "bi_cross_attn":
            experiment_name = "EnhancedVitBertBiAttetion" + experiment_name
    else:
        if args.fuse == "concat":
            experiment_name = "VitBertConcat" + experiment_name
        elif args.fuse == "cross_attn":
            experiment_name = "VitBertCrossAttetion" + experiment_name
        elif args.fuse == "bi_cross_attn":
            experiment_name = "VitBertBiAttetion" + experiment_name

    # -------------------------------------------------------------------------
    """
    Adjust logging path here.
    """
    experiment_name += f"(32_6e-6_epoch11)"
    
    if not os.path.exists('Logs'):
        os.makedirs('Logs')
    file_handler = logging.FileHandler(f'Logs/qwen32B/{experiment_name}.txt')
    file_handler.setLevel(level=logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    # -------------------------------------------------------------------------
    trained_model_path += f'/{args.dataset}/{experiment_name}.pth'
    
    f1_list, recall_list, precision_list, acc_list = [], [], [], []
    times = 5
    for _ in range(times):
        logger.info(f"device:{device}")
        
        f1_log = train(train_data, val_data, test_data, device, experiment_name, pre_fuse=args.pre_fuse, 
                       fuse=args.fuse, dataset_name=args.dataset, without_ID=args.without_ID, without_TM=args.without_TM, 
                       without_CIM=args.without_CIM, without_CA=args.without_CA)
        
        f1_list.append(f1_log['F1_best_test']['f1'])
        recall_list.append(f1_log['F1_best_test']['recall'])
        precision_list.append(f1_log['F1_best_test']['precision'])
        acc_list.append(f1_log['F1_best_test']['acc'])

    logger.info(f'Average ACC/Precision/Recall/F1: {round(sum(acc_list) / times, 2)}/{round(sum(precision_list) / times, 2)}/{round(sum(recall_list) / times, 2)}/{round(sum(f1_list) / times, 2)}')
    logger.info(f'end')