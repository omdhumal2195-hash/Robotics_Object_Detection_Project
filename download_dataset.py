"""Download the Roboflow dataset. Optional; the repo already includes version 1.

Requires: pip install roboflow
Set ROBOFLOW_API_KEY in the environment. Do not hard-code keys.
"""
import os
from pathlib import Path


def main():
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise ValueError(
            "Roboflow API key not found. Set the ROBOFLOW_API_KEY environment variable."
        )

    try:
        from roboflow import Roboflow
    except ImportError as exc:
        raise ImportError("Install the optional dependency with: pip install roboflow") from exc

    rf = Roboflow(api_key=api_key)
    project = rf.workspace("oms-workspace-lpo2o").project("robotics-object-detection-rppuq")
    dataset = project.version(1).download("yolov8")
    print("Dataset downloaded successfully!")
    print("Dataset location:", dataset.location)

    data_yaml = Path(dataset.location) / "data.yaml"
    if data_yaml.is_file():
        print(f"Update training with: python -m src.train --data {data_yaml}")


if __name__ == "__main__":
    main()
