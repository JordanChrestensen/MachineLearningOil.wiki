# Simulator & Desmos Verification (`mathstuff.py` & Desmos 2D/3D)

This guide covers how to run and use [`mathstuff.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/mathstuff.py) (`SpillSimApp`) to test **SegFormer-B2** oil-spill detections (I have it set up to parse embedded XMP/EXIF telemetry from oil spill images taken on a DJI drone for simulation), adjust live flight, gimbal, and camera preset controls, export interactive **Folium** satellite maps, and cross-check pixel-to-ground ray-casting and spill geometry in **Desmos 2D and 3D**.

The Desmos graphs linked below are personal in-development scratch/test graphs I am using to work out and test the targeting and projection math for the drone, and are **still in development** (not really meant as a finished tool for other people to use):
- **Desmos 2D Calculator (personal in-development math):** [Desmos 2D](https://www.desmos.com/calculator/sd4w2yqyti)
- **Desmos 3D Calculator (personal in-development math):** [Desmos 3D](https://www.desmos.com/3d/7nlrjkhqtx)

---

## Why Use Both `mathstuff.py` and Desmos?

- **`mathstuff.py` (`SpillSimApp`)** is the interactive Tkinter/OpenCV desktop simulator that runs the full perception-to-GIS chain on aerial test frames: loading the SegFormer model (`./segformer-oil-spill-final` or a selected model folder), reading embedded XMP/EXIF metadata when available, finding the largest spill contour and thickest interior sampling point via Euclidean Distance Transform (or manual click), projecting contour points and target coordinates to WGS-84 GPS, and generating a Folium satellite map.
- **Desmos (2D & 3D)** is what I use to test the math and develop the targeting logic for the drone in real time before or alongside putting it into code. These graphs are still in development for my own math iteration rather than a polished public tool.

---

## Running [`mathstuff.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/mathstuff.py) (`SpillSimApp`)

Start the desktop simulator from the repository root:

```bash
python mathstuff.py
```

### Key Features & Controls in `SpillSimApp`
- **Automatic or Manual Model Selection**: Automatically loads `./segformer-oil-spill-final` if present, or lets you browse and select another model directory from the UI.
- **Embedded XMP/EXIF Telemetry Extraction**: Reads GPS coordinates, relative altitude, gimbal pitch/yaw, and zoom metadata when embedded in test images (for example, DJI oil-spill test imagery used during simulation rather than the final UAV telemetry source).
- **Camera Presets & Live Sliders**: Lets you select camera FOV/preset parameters and adjust altitude, gimbal pitch, yaw, and zoom sliders to test how the ground footprint and target GPS shift.
- **Custom GPS Lock (`Lock custom Lat/Lon`)**: Lets you override image latitude/longitude with custom coordinates while sweeping altitude, gimbal pitch, yaw, and zoom sliders.
- **Target Selection Modes**:
  - **Automatic (`DistanceTransform`)**: Isolates the largest spill contour and picks the deepest interior pixel (center of the largest inscribed circle inside the spill).
  - **Manual Click**: Click directly on the canvas to test pixel-to-ground ray projection and target GPS conversion for any chosen point.
- **Interactive Folium Satellite Map (`Open Satellite Map`)**: Exports an interactive map (using Google Satellite / Esri World Imagery tiles) showing the projected oil-spill GPS polygon, drone and target markers, ground-distance vectors, and an optional perspective-warped drone photo overlay.

---

## Math & Geometry in Desmos (2D & 3D)

My [Desmos 2D](https://www.desmos.com/calculator/sd4w2yqyti) and [Desmos 3D](https://www.desmos.com/3d/7nlrjkhqtx) graphs are in-development math graphs I use while working out the targeting and camera projection math for the drone:
- **2D Graph ([Desmos 2D](https://www.desmos.com/calculator/sd4w2yqyti))**: In-development workspace for testing 2D geometry, contours, and targeting math.
- **3D Graph ([Desmos 3D](https://www.desmos.com/3d/7nlrjkhqtx))**: In-development workspace for testing 3D camera rays, ground/water-plane projection, and spatial targeting math.

---

## Common Troubleshooting in `SpillSimApp`

- **Unexpected target jump when switching between automatic and manual targeting**: Confirm whether `DistanceTransform` mode or `Manual Click` mode is active, and check whether `Lock custom Lat/Lon` is overriding the image's embedded GPS tags.
- **Warped overlay or polygon looks shifted on the Folium map**: Re-check altitude, gimbal pitch/yaw, zoom, camera preset/FOV, and reference `(lat_0, lon_0)` values to make sure the slider or telemetry state matches the frame you are inspecting.