# Oil Spill Detection & Autonomous Sampling Wiki

Welcome to the technical documentation for **MachineLearningOil**—the perception, geospatial targeting, and edge-deployment pipeline for autonomous aerial oil spill detection and physical water sampling.

While the main repository [README](https://github.com/JordanChrestensen/MachineLearningOil#readme) covers quick-start installation and CLI commands, this wiki documents the underlying system architecture, mathematical derivations, simulation tools, and edge deployment workflows.

---

## System Architecture Overview

The pipeline connects aerial image capture to autonomous flight guidance across four stages:

```text
[Aerial Camera / Drone Telemetry]
               │
               ▼
[1. Semantic Segmentation]  ──► SegFormer-B2 (PyTorch → ONNX → TensorRT FP16)
               │
               ▼
[2. Contour & Target Math]  ──► Largest Spill Isolation + Euclidean Distance Transform
               │
               ▼
[3. Pixel-to-GPS Projection]──► Pinhole Ray-Casting + Quaternions + WGS-84 Conversion
               │
               ▼
[4. GIS & Flight Guidance]  ──► Folium Satellite Overlays / MAVLink Guided Waypoints (coming next update)