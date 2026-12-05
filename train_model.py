
"""Convenience wrapper for custom YOLOv8 training."""
from src.train import train

if __name__ == "__main__":
    train(
        data="dataset/data.yaml",
        model_name="yolov8n.pt",
        epochs=50,
        imgsz=416,
        batch=2,
        workers=0,
    )

    print("Model training completed.")
    print("Check runs/robotics/yolov8_custom_dataset_v2/weights/best.pt")
 