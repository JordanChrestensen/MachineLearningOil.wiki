# Oil Spill Detection & Autonomous Sampling Wiki

Welcome to the technical documentation for **MachineLearningOil**, the detection, geospatial targeting, and edge-deployment pipeline for the autonomous aerial oil spill detection and physical water sampling.

While the main repository [README](https://github.com/JordanChrestensen/MachineLearningOil#readme) covers quick-start installation and CLI commands, this wiki documents how the system fits together, the math behind spill targeting and GPS projection, the simulation and my personal Desmos tools, and the edge deployment workflow.

---

## System Architecture Overview

The pipeline turns aerial camera frames and flight/gimbal telemetry into spill targets, satellite map overlays, and flight guidance across four stages:

```text
[Aerial Camera / Drone Telemetry]
               │
               ▼
[1. Semantic Segmentation]  ──► SegFormer-B2 (PyTorch -> ONNX -> TensorRT FP16)
               │
               ▼
[2. Contour & Target Math]  ──► Largest Spill Isolation + Euclidean Distance Transform
               │
               ▼
[3. Pixel-to-GPS Projection]──► Pinhole Ray-Casting + Quaternions + WGS-84 Conversion
               │
               ▼
[4. GIS & Flight Guidance]  ──► Folium Satellite Overlays / MAVLink Guided Waypoints (coming next update)
```

---

## Wiki Pages

* **[Training & Dataset Pipeline](https://github.com/JordanChrestensen/MachineLearningOil/wiki/Training%E2%80%90and%E2%80%90Dataset.md)** - Creating or exporting datasets in Roboflow, organizing folders, rasterizing YOLO polygons into binary masks (`formatdata.py`), training SegFormer-B2 (`trainmodel.py`), evaluating metrics and Gradio previews (`viewmodeldata.py`, `testmodel.py`), and exporting/compiling for the Jetson Orin Nano (`export_onnx.py` + `trtexec`).
* **[Geospatial & Mathematical Pipeline](https://github.com/JordanChrestensen/MachineLearningOil/wiki/Geospatial%E2%80%90and%E2%80%90Math%E2%80%90Pipeline.md)** - Plain-English walkthroughs and equations for Softmax/interpolation, morphological cleanup, polygon area, Euclidean Distance Transform targeting, 3D ray casting, and WGS-84 GPS conversion.
* **[Simulator & Desmos Verification](https://github.com/JordanChrestensen/MachineLearningOil/wiki/Simulator%E2%80%90and%E2%80%90Desmos.md)** - Running `mathstuff.py` (`SpillSimApp`) with test telemetry (including DJI sample images), live sliders, target modes, and Folium satellite maps, plus personal in-development 2D and 3D Desmos math graphs.

---

## Hardware & Software Stack

| Subsystem | Specification / Implementation |
| :--- | :--- |
| **Segmentation Model** | Fine-tuned **SegFormer-B2** (`nvidia/mit-b2` -> `segformer-oil-spill-final`) |
| **Training Workstation** | NVIDIA GeForce RTX 5080, 64 GB RAM |
| **Onboard Edge Compute** | NVIDIA Jetson Orin Nano (TensorRT FP16, ~82.30 ms / ~12.2 FPS) |
| **Flight Controller** | Pixhawk 6X running ArduCopter v4.7.2 (MAVLink over Serial/UDP & Ethernet) |
| **Simulation & GIS** | Python (`Tkinter`, `OpenCV`, `PyTorch`, `Folium`), Desmos 2D/3D (in development) |

---

## Current Status

* **Completed:** SegFormer-B2 fine-tuning and evaluation suite, ONNX export and TensorRT `.engine` compilation on the Jetson Orin Nano, `mathstuff.py` desktop simulator with Folium satellite map export, and MAVLink link verification.
* **In Progress / Next:** Automated periodic frame capture on the Jetson Orin Nano and live MAVLink guided-mode waypoint generation for autonomous water sampling.