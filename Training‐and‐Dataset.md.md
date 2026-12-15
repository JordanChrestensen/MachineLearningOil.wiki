# Training & Dataset Pipeline (Beginner-Friendly Guide)

This guide explains the complete workflow for **MachineLearningOil** from scratch, starting from raw aerial photos, building a labeled dataset in **Roboflow**, converting labels into pixel masks ([`formatdata.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/formatdata.py)), training the **SegFormer-B2** neural network ([`trainmodel.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/trainmodel.py)), checking how well it works ([`viewmodeldata.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/viewmodeldata.py) and [`testmodel.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/testmodel.py)), and compiling the model so it runs at high speed on the **NVIDIA Jetson Orin Nano** ([`export_onnx.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/export_onnx.py) + `trtexec --onnx=segformer_oil.onnx --saveEngine=segformer_oil.engine --fp16`).

---

## Core Concepts (If You Are New to This)

Before running any code, here is how the pieces fit together:

- **What is Semantic Segmentation?**
  Unlike standard object detection (which draws a rectangular box around an object), **semantic segmentation** classifies **every single pixel** in an image. For this project, the model looks at an aerial drone photo and decides for every pixel whether it is **water/background (`0`)** or **oil spill (`1`)**.
- **What is SegFormer-B2 (`nvidia/mit-b2`)?**
  SegFormer-B2 is a pre-trained vision transformer model created by NVIDIA. Instead of training a neural network from zero (which requires massive datasets and weeks of compute), we start with `nvidia/mit-b2`—which already understands edges, textures, and shapes—and **fine-tune** it on our aerial oil spill images.
- **Why Do We Have Multiple File Formats (`.txt` → `.png` → PyTorch → `.onnx` → `.engine`)?**
  1. **YOLO `.txt` polygons** (exported from Roboflow) are human-readable lists of outline coordinates—easy to draw in a web browser, but not what SegFormer expects during training.
  2. **Binary `.png` masks** are black-and-white images where pixel value `0` = water and `1` = oil. SegFormer compares its predictions directly against these masks while learning.
  3. **PyTorch weights (`segformer-oil-spill-final`)** are the trained model files saved on your desktop PC.
  4. **ONNX (`segformer_oil.onnx`)** is a universal neural network exchange format that bridges PyTorch on your desktop PC to NVIDIA's deployment tools.
  5. **TensorRT Engine (`segformer_oil.engine`)** is a hardware-locked, ultra-fast model compiled specifically for the GPU inside the **NVIDIA Jetson Orin Nano**.

---

## End-to-End Pipeline Summary

| Stage | Where It Runs | Tool / Script | Input | Output |
| :--- | :--- | :--- | :--- | :--- |
| **1. Label & Export** | Browser (Roboflow) | Roboflow Web App | Raw aerial images | Images + YOLO `.txt` polygon files |
| **2. Mask Creation** | Desktop Workstation | [`formatdata.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/formatdata.py) | `images/` + `labels/` | Binary `.png` segmentation masks |
| **3. Model Training** | Desktop Workstation (GPU) | [`trainmodel.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/trainmodel.py) | Images + binary masks | `./segformer-oil-spill-final/` |
| **4. Metrics & Visual Test** | Desktop Workstation | [`viewmodeldata.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/viewmodeldata.py), [`testmodel.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/testmodel.py) | Trained model + images | Accuracy/mIoU plots, Excel report, Gradio UI |
| **5. ONNX Export** | Desktop Workstation | [`export_onnx.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/export_onnx.py) | `./segformer-oil-spill-final/` | `segformer_oil.onnx` (+ `.data`) |
| **6. Edge Compilation** | NVIDIA Jetson Orin Nano | `trtexec --onnx=segformer_oil.onnx --saveEngine=segformer_oil.engine --fp16` | `segformer_oil.onnx` (+ `.data`) | `segformer_oil.engine` (~82.30 ms / ~12.2 FPS) |

---

## Step 1: Creating & Downloading a Dataset in Roboflow

**Roboflow** is a web-based tool for uploading images, tracing objects with polygons, splitting data into training/testing sets, and exporting clean label files.

### 1A. Create a Project and Upload Aerial Images
1. Sign in to [Roboflow](https://roboflow.com/) and click **Create New Project**.
2. Set the **Project Type** to **Instance Segmentation** (or **Semantic Segmentation**) so you can trace exact irregular oil slick shapes rather than boxes.
3. Name your annotation class clearly (for example, `oil`) and keep that exact class name consistent across every image.
4. Upload your aerial/drone images of oil spills (and optionally clean water frames so the model learns not to false-trigger on sun glare, waves, or boat wakes).

### 1B. Annotate the Oil Spills
1. Open each image in the Roboflow annotation editor and select the **Polygon Tool** (or Smart Polygon).
2. Click along the outer boundary of each oil slick to trace its shape, closing the loop back at your starting point.
3. **Tips for clean labels:**
   - Trace the actual slick edge closely, sloppy polygons teach the model blurry boundaries.
   - Do not label bright sun reflections or whitecaps as oil unless oil is visibly present there.
   - If an oil spill has multiple disconnected patches in one frame, trace each patch as its own polygon.

### 1C. Generate a Version & Export in YOLO Format
1. Once all images are labeled, go to **Generate** in the left sidebar.
2. **Train / Valid / Test Split**: A typical starting split is **70%–80% Train**, **10%–20% Valid**, and **10% Test**.
3. **Preprocessing & Augmentations**: Keep preprocessing simple (e.g., auto-orient and resize if desired). Avoid heavy color distortions that could make clean water look like oil sheen.
4. Click **Generate** to lock in a dataset version.
5. Click **Export Dataset**, choose **YOLOv8** (or **YOLO Segmentation** `.txt` polygon format), and download the `.zip` archive to your computer.

---

## Step 2: Folder Setup & Converting Labels to Masks ([`formatdata.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/formatdata.py))

### Why This Step Exists
Inside your downloaded Roboflow `.zip`, every image has a matching `.txt` file containing lines like:
```text
0 0.412 0.531 0.448 0.540 0.435 0.582 ...
```
The first number (`0`) is the class ID, and the remaining pairs are normalized `(x, y)` coordinates between `0.0` and `1.0` representing polygon corners. SegFormer cannot train directly on `.txt` coordinate lists—it needs a **mask image** of the exact same width and height as the photo where every oil pixel is `1` and every water pixel is `0`. [`formatdata.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/formatdata.py) automates this conversion.

### Where to Put Your Downloaded Files
Extract your Roboflow `.zip` archive and organize your base directory (`base_dir`) like this:

```text
<base_dir>/
├── images/
│   ├── frame_001.jpg
│   ├── frame_002.jpg
│   └── ...
└── labels/
    ├── frame_001.txt
    ├── frame_002.txt
    └── ...
```

> **Note on Roboflow Subfolders:** Roboflow exports usually split files into `train/images`, `train/labels`, `valid/images`, `valid/labels`, and `test/images`, `test/labels`. Either move or copy your images into `<base_dir>/images/` and your `.txt` files into `<base_dir>/labels/`, or update `img_dir` and `label_dir` inside [`formatdata.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/formatdata.py) to match your folder paths. Every image filename must match its `.txt` filename (for example, `frame_001.jpg` paired with `frame_001.txt`).

### Run [`formatdata.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/formatdata.py)
Open [`formatdata.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/formatdata.py), update the path variables to match your local machine, and run:

```bash
python formatdata.py
```

When finished, you will have binary `.png` masks corresponding to your images. *(If you open one of these masks in a standard photo viewer, it can look nearly all black because pixel values `0` and `1` are almost invisible to the human eye this is expected.)*

---

## Step 3: Fine-Tuning SegFormer-B2 ([`trainmodel.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/trainmodel.py))

### What [`trainmodel.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/trainmodel.py) Does
[`trainmodel.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/trainmodel.py) loads the pre-trained `nvidia/mit-b2` vision transformer from Hugging Face, sets up a 2-class segmentation head (`0` = background/water, `1` = oil spill), and trains the model on your formatted images and binary masks:

- **Base Model**: `nvidia/mit-b2`
- **Training Epochs**: `50` (50 full passes through the training dataset)
- **Learning Rate**: `6e-5` (`0.00006` this is small enough to adapt pre-trained features cleanly without washing out what the backbone already learned)
- **Output Folder**: `./segformer-oil-spill-final/` (stores the trained model weights and image processor configuration)

### What It Needs to Run On
- **GPU & Memory**: A CUDA-enabled NVIDIA GPU is strongly recommended (I trained on an **NVIDIA GeForce RTX 5080** with **64 GB RAM**).
- **Network Access**: Required on the first run to download `nvidia/mit-b2` weights and processor files from Hugging Face.

### Run Training
Verify your dataset, mask, and output directory paths in [`trainmodel.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/trainmodel.py), then run:

```bash
python trainmodel.py
```

Once training finishes, verify that `./segformer-oil-spill-final/` contains your saved model and processor files before moving to evaluation.

---

## Step 4: Evaluating & Visually Testing the Model

Before using a model on live or simulated mission data, check both its **quantitative metrics** and its **visual predictions**.

### 4A. Dataset Metrics ([`viewmodeldata.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/viewmodeldata.py))
Run [`viewmodeldata.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/viewmodeldata.py) to evaluate `./segformer-oil-spill-final/` across your dataset, generate `.png` metric plots, and export an Excel report:

```bash
python viewmodeldata.py
```

How to interpret each metric:
- **Accuracy**: Percentage of all pixels predicted correctly. *(Be careful: if a frame is mostly open water, predicting "no oil" everywhere can still give high accuracy.)*
- **Precision**: Out of every pixel the model labeled as oil, what fraction actually is oil? Lower precision points to false positives from sun glare, foam, or wakes.
- **Recall**: Out of every true oil pixel in the ground-truth mask, what fraction did the model find? Lower recall points to missed oil slicks or clipped edges.
- **mIoU (Mean Intersection over Union)**: Measures the overlap between predicted and ground-truth masks divided by their union, averaged across classes. Higher mIoU means more accurate spill boundaries.

### 4B. Visual Testing UI ([`testmodel.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/testmodel.py))
[`testmodel.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/testmodel.py) starts a local Gradio web app on `0.0.0.0:7860` so you can test images interactively in your browser:

```bash
python testmodel.py
```

Open `http://<host-ip>:7860` (or `http://localhost:7860` on the same machine) to view confidence values, segmented spill boundaries, side-by-side comparisons, and exported images.

---

## Step 5: Translating the Model to the NVIDIA Jetson Orin Nano

### Why You Export to ONNX First and Compile on the Jetson
Your desktop workstation runs standard PyTorch on a desktop GPU, while the UAV carries an **NVIDIA Jetson Orin Nano** for onboard edge inference. Because TensorRT `.engine` files are **locked to the specific GPU hardware and TensorRT version** that compiled them, you do not copy `.engine` files from a desktop GPU to the Jetson, instead, you export to **ONNX** on your workstation and compile the `.engine` directly on the **Jetson Orin Nano**.

### What It Needs to Run On
- **Export Workstation**: Python with `torch`, `transformers`, `onnx`, and `onnxscript` installed, plus your trained `./segformer-oil-spill-final/` directory.
- **Target Edge Device**: **NVIDIA Jetson Orin Nano** with TensorRT installed (`libnvinfer-bin` / `/usr/src/tensorrt/bin/trtexec` available on `PATH` or invoked directly).
- **Required ONNX Files Together**: Both `segformer_oil.onnx` and `segformer_oil.onnx.data` (when external weights are created) must be placed in the same working directory when `trtexec` parses the model.

### 5A. Export PyTorch to ONNX ([`export_onnx.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/export_onnx.py))
On your training workstation, run:

```bash
python export_onnx.py
```

This generates `segformer_oil.onnx` (and `segformer_oil.onnx.data` when external weight storage is emitted).

### 5B. Transfer to the Jetson Orin Nano
Copy `segformer_oil.onnx` (and `segformer_oil.onnx.data` if present) to your Jetson Orin Nano:

```bash
scp segformer_oil.onnx segformer_oil.onnx.data <jetson-user>@<jetson-ip>:~/models/
```

*(If your export only generated `segformer_oil.onnx`, copy just `segformer_oil.onnx`.)*

### 5C. Compile `segformer_oil.engine` on the Jetson Orin Nano
On the Jetson Orin Nano, navigate to the directory containing your ONNX file(s) and run:

```bash
cd ~/models
trtexec --onnx=segformer_oil.onnx --saveEngine=segformer_oil.engine --fp16
```

- `--onnx=segformer_oil.onnx`: Input ONNX model file.
- `--saveEngine=segformer_oil.engine`: Output compiled TensorRT engine file.
- `--fp16`: Enables FP16 half-precision execution on TensorRT 10.x builds (such as JetPack 6.x) for faster inference and lower memory use on the Orin Nano. *(Note: TensorRT 11.x removes legacy precision flags like `--fp16` in favor of strongly typed networks or offline AutoCast.)*

On the Jetson Orin Nano, When I compiled `segformer_oil.engine` I achieved **82.30 ms** inference latency (**~12.2 FPS**), **1.00** max confidence, and **5.42%** coverage on aerial test imagery.

---

## Common Troubleshooting for Beginners

- **Missing file or folder errors (`FileNotFoundError`)**: Check that `base_dir`, `img_dir`, `label_dir`, and model paths inside [`formatdata.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/formatdata.py), [`trainmodel.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/trainmodel.py), and [`viewmodeldata.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/viewmodeldata.py) match your local directory layout.
- **Mismatched image and label names**: Every file in `images/` (e.g., `photo_01.jpg`) needs a matching `.txt` polygon file in `labels/` (`photo_01.txt`).
- **Binary `.png` masks look dark in image viewers**: Pixel values `0` and `1` are near-black visually, this is expected for raw class-ID masks. Use [`viewmodeldata.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/viewmodeldata.py) or [`testmodel.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/testmodel.py) to inspect visual overlays.
- **Missing `onnxscript` or ONNX export errors during [`export_onnx.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/export_onnx.py)**: Ensure `onnx` and `onnxscript` are installed in your training Python environment and check that the input model folder path is valid.
- **`trtexec: command not found` on the Jetson**: Verify `libnvinfer-bin` is installed or run `/usr/src/tensorrt/bin/trtexec --onnx=segformer_oil.onnx --saveEngine=segformer_oil.engine --fp16` directly.
- **ONNX parser error about missing external weights**: Keep `segformer_oil.onnx` and `segformer_oil.onnx.data` together in the same folder when running `trtexec --onnx=segformer_oil.onnx --saveEngine=segformer_oil.engine --fp16`.