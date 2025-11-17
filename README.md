# MemoDetector

This is the official code repo for our paper: [Enhancing Meme Emotion Understanding with Multi-Level Modality Enhancement and Dual-Stage Modal Fusion](https://www.arxiv.org/abs/2511.11126).

## 0 Environment Setup

Please follow the below instructions to prepare the required environment.

```
conda create -n meme python=3.12
conda activate meme
pip install -r requirements.txt
```

## 1 Data Preparation

We have already given some examples for the data format in [data/MET-MEME](https://github.com/singing-cat/MemoDetector/tree/main/data/MET-MEME). These json files contain our four-step enhancement text for each meme. Complete json files for MET-MEME and MOOD can be downloaded [here](https://drive.google.com/drive/folders/1HIxorMuTg_JdA4mAKTxCZw_i82UEq5Yd?usp=drive_link).

In addition, meme image files are not included in our repo. They can be downloaded in official data repo for [MET-MEME](https://github.com/liaolianfoka/MET-Meme-A-Multi-modal-Meme-Dataset-Rich-in-Metaphors) and [MOOD](https://github.com/shiv6891/ALFRED_MemeEmotionDetection). Please download these meme images and place them in following paths: `data/MET-MEME/image` and `data/mood/mood_images`.

## 2 Training

You can train *MemoDetector* under different settings using corresponding command line instructions. For example, if you want to train full setting *MemoDetector* mentioned in our paper, you can run following instructions:

```
python train.py --pre_fuse --fuse bi_cross_attn --dataset metmeme --device 0
```

If you want to run other ablations, please change cmd options.

## 3 Evaluation


Final test results can be found in Logs folder, where the average metrics of 5 runnings are recorded.
