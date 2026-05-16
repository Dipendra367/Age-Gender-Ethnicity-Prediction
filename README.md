# Age, Gender & Ethnicity Prediction

Multi-task CNN for predicting age, gender, and ethnicity from face images.

## Dataset
Download UTKFace from: https://www.kaggle.com/datasets/jangedoo/utkface-new
Place all images in `/UTKFace` folder.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python train.py      # train from scratch
python evaluate.py   # evaluate model
python demo.py       # run gradio demo
```

## Notes
- Model already included: best_multitask_model.pth
- No GPU required, CPU only
- Python 3.10+
