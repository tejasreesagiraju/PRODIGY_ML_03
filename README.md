# Hand Gesture Recognition (LeapGestRecog)

This project trains a hand gesture classifier on the provided `archive/leapGestRecog` dataset.

## Project files

- `src/dataset.py`: dataset scanning and loading
- `src/model.py`: ResNet18 model factory
- `src/train.py`: training loop with validation and checkpointing
- `src/predict.py`: inference on image and video
- `src/utils.py`: helper functions

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train

```bash
python src/train.py --data_dir archive/leapGestRecog --epochs 10 --batch-size 32 --out_dir checkpoints
```

## Predict on image

```bash
python src/predict.py --checkpoint checkpoints/best.pth --image path/to/image.png
```

## Predict on video

```bash
python src/predict.py --checkpoint checkpoints/best.pth --video path/to/video.mp4
```
