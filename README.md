# Robotics Object Detection and Distance Estimation

## Project Overview

This project uses a custom-trained YOLOv8n model to detect three navigation-related objects:

- Traffic Cone
- Barrier
- Stop Sign

It also estimates approximate object distance using monocular camera geometry and explores ONNX FP32 and INT8 quantization for CPU inference optimization.

## Features

- YOLOv8n transfer learning on a custom 3-class dataset
- Object detection with bounding boxes and confidence scores
- Geometry-based approximate distance estimation
- Independent test dataset evaluation
- ONNX FP32 model export
- Dynamic INT8 quantization
- CPU inference benchmarking
- GPU benchmarking using Google Colab Tesla T4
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

The custom dataset contains 2,218 images.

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

### Camera Focal-Length Calibration

The calibration utility was used to estimate the camera focal length using reference measurements.

Command:

```powershell
python calibrate.py --distance 0.5 --width 0.09 --bbox-width 569
```

Output:

```text
Estimated focal length: 3161.11 pixels
Use this value with main.py --focal-length
```

Estimated focal length: **3161.11 pixels**.

This value is based on the supplied reference measurements and camera setup. It is not a universal focal length for every camera or resolution.

### Calibrated Distance Estimation Test

The calibrated focal length was supplied to the detection program:

```powershell
python main.py --source "dataset\images\test\cone_mb_test_00003.jpg" --weights "models\best.pt" --confidence 0.50 --focal-length 3161.11 --output "runs\detect\cone_calibrated.jpg"
```

Recorded detection result:

| Parameter | Result |
|---|---:|
| Detected Object | Cone |
| Confidence | 52.24% |
| Bounding Box | [324.7, 139.4, 512.0, 512.0] |
| Focal Length | 3161.11 px |
| Estimated Distance | **5.06 m** |
| Objects Detected | 1 |

Annotated output:

`runs/detect/cone_calibrated.jpg`

The model detected one cone and estimated its distance as 5.06 m using the supplied focal length.

This is an estimated distance, not a ground-truth measurement. Further validation against physically measured distances is required to determine real-world estimation accuracy.

Distance outputs are approximate and depend on camera calibration, accurate object dimensions, and bounding-box quality.
## Edge Optimization

The trained PyTorch model was exported to ONNX FP32 and dynamically quantized to INT8 using ONNX Runtime.

### Model Size Comparison

| Model | Format | Size |
|---|---|---:|
| best.pt | PyTorch FP32 | 6.17 MB |
| best.onnx | ONNX FP32 | 12.09 MB |
| best_int8.onnx | ONNX Dynamic INT8 | 3.23 MB |

Dynamic INT8 quantization reduced the ONNX model size by approximately 73.3% compared with FP32 ONNX.

### ONNX Test Evaluation

Both ONNX models were evaluated on the same 322-image test dataset.

| Metric | ONNX FP32 | ONNX INT8 |
|---|---:|---:|
| Precision | 66.01% | 62.60% |
| Recall | 55.88% | 47.27% |
| mAP50 | 57.33% | 50.06% |
| mAP50-95 | 37.70% | 33.63% |

INT8 quantization reduced model size but also reduced detection accuracy.

### CPU Inference Benchmark

Hardware: Intel Core i7-7500U @ 2.70 GHz  
Runtime: ONNX Runtime CPUExecutionProvider  
Input: Synthetic tensor of shape 1 × 3 × 416 × 416  
Method: 10 warm-up iterations followed by 100 measured inference iterations.

| Model | Average Inference | FPS |
|---|---:|---:|
| ONNX FP32 | 35.53 ms | 28.15 |
| ONNX Dynamic INT8 | 484.40 ms | 2.06 |

These measurements represent inference-only performance with synthetic input. They do not represent the complete image or video processing pipeline.

### GPU Benchmark

GPU benchmarking was performed separately using Google Colab with a Tesla T4 GPU.

Benchmark configuration:
- Image size: 640
- Warm-up iterations: 5
- Measured iterations: 30
- CPU and GPU models benchmarked separately

| Execution Device | FPS |
|---|---:|
| Google Colab CPU | 7.71 |
| NVIDIA Tesla T4 GPU | 85.47 |

The Tesla T4 achieved approximately 11.09 times the FPS of the Colab CPU in this benchmark.

These GPU results belong to the Colab environment and should not be directly compared with the laptop ONNX benchmark because the hardware, input size, and benchmark setup differ.

### Optimization Observations

- ONNX FP32 provides a compact inference deployment format, although its file size is larger than the PyTorch checkpoint.
- Dynamic INT8 reduced model size by approximately 73.3%.
- INT8 inference was slower on the available CPU.
- INT8 also showed a reduction in detection accuracy.
- The Tesla T4 GPU benchmark demonstrated substantially higher throughput than the Colab CPU benchmark.

The results demonstrate the trade-off between model size, inference speed, and detection accuracy.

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

Specify a custom output path:

```powershell
python main.py --source samples/traffic_cones_sample.jpg --weights models/best.pt --output runs/detect/distance_test.jpg
```

The annotated output image is saved to the specified path. If no output path is provided, the application uses its default output location.

## Unit Tests

Run the unit tests:

```powershell
python -m pytest tests/ -v
```

**Test status:** 13 tests passed using pytest.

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
- Validate the calibrated focal length and distance estimates against physically measured distances under different camera conditions.
- Use accurate real-world object dimensions.
- Investigate quantization methods that preserve accuracy and improve CPU performance.
- Benchmark on edge hardware such as NVIDIA Jetson.
- Explore pruning and additional lightweight inference methods.

## Conclusion

This project demonstrates custom YOLOv8 transfer learning, navigation-related object detection, geometry-based approximate distance estimation, ONNX export, INT8 quantization, and CPU/GPU benchmarking.

The evaluation results demonstrate the trade-offs between model size, inference speed, and detection accuracy. The project also highlights the importance of camera calibration and hardware-specific benchmarking for practical robotics applications.
## Dataset Download

The complete custom YOLOv8 dataset is available in GitHub Releases.

**[Download Dataset v1.0.0](https://github.com/omdhumal2195-hash/Robotics_Object_Detection_Project/releases/download/v1.0.0/dataset_release.zip)**

- Total Images: 2,218
- Train: 1,545
- Validation: 351
- Test: 322
- Classes: barrier, cone, stop_sign
- Format: YOLO

**SHA256:**
`5F2F530D00A502AD38EDBB5572577E4A380670DF53CEC29222067467816B0AE7`

## Contact

- **Name:** Om Ravindra Dhumal
- **Phone:** 7822878172
- **Email:** omdhumal2195@gmail.com
- **GitHub:** [omdhumal2195-hash](https://github.com/omdhumal2195-hash)