# Robotics Object Detection and Distance Estimation

## Project Overview

This project uses a custom-trained YOLOv8n model to detect three navigation-related objects:

- Traffic Cone
- Barrier
- Stop Sign

It also estimates approximate object distance using monocular camera geometry and explores ONNX and INT8 optimization for CPU inference.

## Features

- YOLOv8n transfer learning on a custom 3-class dataset
- Object detection with bounding boxes and confidence scores
- Geometry-based approximate distance estimation
- Test dataset evaluation
- ONNX FP32 model export
- Dynamic INT8 quantization
- CPU inference benchmarking
- Modular Python implementation
- Unit testing

## Technologies

- Python 3.13
- Ultralytics YOLOv8
- PyTorch
- OpenCV
- NumPy
- ONNX
- ONNX Runtime

## Dataset

The custom dataset contains 2,218 images:

| Split | Images |
|---|---:|
| Training | 1,545 |
| Validation | 351 |
| Testing | 322 |
| **Total** | **2,218** |

Classes:

| Class ID | Class Name |
|---:|---|
| 0 | barrier |
| 1 | cone |
| 2 | stop_sign |

The dataset is not included in this Git repository. The training dataset and its configuration must be provided locally before training.

## Model Training

A pretrained YOLOv8n model was fine-tuned using transfer learning.

Training configuration:

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Epochs | 50 |
| Image Size | 416 |
| Batch Size | 2 |
| Device | CPU |

Best checkpoint:

`runs/detect/runs/robotics/yolov8_custom_dataset_v2/weights/best.pt`

### Validation Results

| Metric | Result |
|---|---:|
| Precision | 0.630 |
| Recall | 0.56869 |
| mAP50 | 0.56725 |
| mAP50-95 | 0.37208 |

### Independent Test Results

The model was evaluated on 322 test images containing 533 object instances.

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Barrier | 0.520 | 0.459 | 0.438 | 0.265 |
| Cone | 0.663 | 0.537 | 0.548 | 0.275 |
| Stop Sign | 0.914 | 0.662 | 0.764 | 0.607 |
| **Overall** | **0.699** | **0.553** | **0.583** | **0.383** |

Stop sign detection performed better than cone and barrier detection. Further dataset improvements are needed, especially for barrier detection.

## Distance Estimation

The project uses the pinhole-camera similar-triangles formula:

`Distance (m) = (Real Object Width (m) × Focal Length (px)) / Bounding Box Width (px)`

Assumed object widths:

| Object | Assumed Width |
|---|---:|
| Cone | 0.30 m |
| Barrier | 1.00 m |
| Stop Sign | 0.75 m |

The default focal length is 800 pixels. This is a placeholder assumption and is not an actual camera-calibrated value.

Distance outputs are approximate. Reliable real-world robotics navigation requires camera calibration and accurate object dimensions.

## Edge Optimization

The trained PyTorch model was exported to ONNX FP32 and dynamically quantized to INT8 using ONNX Runtime.

### CPU Benchmark Results

Hardware: Intel Core i7-7500U @ 2.70 GHz  
Benchmark: 30 iterations using the same sample image.

| Model | Format | Size | CPU FPS |
|---|---|---:|---:|
| best.pt | PyTorch FP32 | 6.17 MB | 15.72 |
| best.onnx | ONNX FP32 | 12.09 MB | 16.11 |
| best_int8.onnx | ONNX Dynamic INT8 | 3.23 MB | 1.67 |

### Optimization Observations

- ONNX FP32 achieved a small speed improvement over PyTorch FP32.
- Dynamic INT8 reduced the model size considerably.
- INT8 inference was slower on the available CPU.
- INT8 inference was tested using the project pipeline.
- GPU benchmarking was not performed because CUDA-compatible GPU hardware was unavailable.

The benchmark results show a trade-off between model size and inference speed.

## Installation

Run these commands in Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Running the Project

Run inference using the PyTorch model:

```powershell
python main.py --source samples/traffic_cones_sample.jpg --weights models/best.pt
```

Run inference using ONNX FP32:

```powershell
python main.py --source samples/traffic_cones_sample.jpg --weights models/best.onnx
```

Run inference using ONNX INT8:

```powershell
python main.py --source samples/traffic_cones_sample.jpg --weights models/best_int8.onnx
```

The annotated output image is saved in the `outputs/` directory by default.

## Unit Tests

Run the unit tests:

```powershell
python -m unittest discover -s tests -v
```

**Test status:** 13 tests passed.

## Project Structure

```text
Robotics_Object_Detection_Project/
│
├── main.py
├── train_model.py
├── calibrate.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── best.pt
│   ├── best.onnx
│   └── best_int8.onnx
│
├── samples/
│   └── traffic_cones_sample.jpg
│
├── src/
│   ├── detection.py
│   ├── distance.py
│   ├── train.py
│   ├── optimize.py
│   └── benchmark.py
│
└── tests/
    ├── test_detection.py
    └── test_distance.py
```

## Limitations and Future Improvements

- Improve cone and barrier detection performance.
- Collect more representative training images.
- Perform real-camera focal length calibration.
- Evaluate quantization accuracy across the complete test dataset.
- Benchmark on GPU or edge hardware such as NVIDIA Jetson.
- Explore pruning and additional lightweight inference methods.

## Conclusion

This project demonstrates custom YOLOv8 transfer learning, object detection, geometry-based approximate distance estimation, and CPU-side model optimization experiments. The evaluation results also demonstrate the trade-offs between model size, inference speed, and detection performance.