from torch import nn as nn
import json
import os
import datetime

def format_time(elapsed):
    '''
    Takes a time in seconds and returns a string hh:mm:ss
    '''
    elapsed_rounded = int(round((elapsed)))

    return str(datetime.timedelta(seconds=elapsed_rounded))


def save_json(file_name, data):
    with open(file_name, 'w', encoding='utf-8') as f:
        f.write(json.dumps(data))


def load_json(file_path):
    with open(file_path, "r") as f:
        return json.load(f)


def save_best_F1(f1_log, log_file_name):
    if not os.path.exists('f1_log'):
        os.makedirs('f1_log')

    with open(f'f1_log/qwen32B/{log_file_name}.txt', 'a' if os.path.exists(f'f1_log/qwen32B/{log_file_name}.txt') else 'w') as f:
        json.dump(f1_log, f)
        f.write('\n')

def metmeme_label_to_int(label):
    if "happiness" in label.lower() or '1' in label:
        return 0
    elif "love" in label.lower() or '2' in label:
        return 1
    elif "anger" in label.lower() or '3' in label:
        return 2
    elif "sorrow" in label.lower() or '4' in label:
        return 3
    elif "fear" in label.lower() or '5' in label:
        return 4
    elif "hate" in label.lower() or '6' in label:
        return 5
    elif "surprise" in label.lower() or '7' in label:
        return 6
    else:
        return -1
    
def mood_label_to_int(label):
    if "fear" in label.lower() or '0' in label:
        return 0
    elif "anger" in label.lower() or '1' in label:
        return 1
    elif "joy" in label.lower() or '2' in label:
        return 2
    elif "sadness" in label.lower() or '3' in label:
        return 3
    elif "surprise" in label.lower() or '4' in label:
        return 4
    elif "disgust" in label.lower() or '5' in label:
        return 5
    else:
        return -1
    
def memotion_label_to_int(label):
    if "positive" in label.lower():
        return 0
    elif "negative" in label.lower():
        return 1
    elif "neutral" in label.lower():
        return 2
    else:
        return -1