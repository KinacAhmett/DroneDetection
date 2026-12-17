# Drone Detection in RGB and Thermal Video

This repository contains a single-class drone detector trained and evaluated on RGB and thermal imagery from the Anti-UAV benchmark.

## Results

| Metric | Validation |
|---|---|
| mAP@0.5 | 0.991 |
| Precision | 0.984 |
| Recall | 0.982 |
| F1 | 0.983 |

Measured on 61,444 images from 32 videos that were not used in training.

## How it works

- The final detector is YOLO11m, trained for 20 epochs at 640 px on 299,056 images.
- A hyperparameter search was also run on YOLOv5; its settings were not used in the final model.

## Dataset

RGB and thermal video from the Anti-UAV benchmark. The data is not included.

## Limitations

- Scores come from the validation set. There is no separate test result.
- One dataset and one class.
- Adversarial patch experiments are in the Temporal-Attention branch and have no reported results.

## Credits

- This work uses the Anti-UAV benchmark and was inspired by the [Anti-UAV project](https://github.com/ZhaoJ9014/Anti-UAV). `detect_tracking.py`, `detect_wrapper/` and `tracking_wrapper/` come from that project, with local changes.
- The hyperparameter search and the final detector use YOLOv5 and YOLO11 by Ultralytics.
- Jiang et al., "Anti-UAV: A Large-Scale Benchmark for Vision-based UAV Tracking", IEEE T-MM 2021.

The original licenses apply to the code listed above.
