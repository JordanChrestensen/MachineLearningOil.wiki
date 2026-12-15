# Geospatial & Mathematical Pipeline (Beginner-Friendly Guide)

This page explains the math behind turning a raw drone photo into a real-world GPS sampling coordinate in [`mathstuff.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/mathstuff.py).
---

## End-to-End Math Pipeline Overview

| Stage | What It Does | Easy to Understand |
| :--- | :--- | :--- |
| **1. Logits, Resizing & Softmax** | Turns raw AI outputs into a probability map matching the photo size | Converts network numbers into a `0%–100%` oil confidence score for every pixel |
| **2. Binary Mask & Morphological Opening** | Thresholds probabilities and cleans up speckles | Removes tiny sun-glint noise and fills tiny pinholes in the oil slick |
| **3. Largest Contour & Shoelace Area** | Isolates the biggest oil slick and calculates its area | Picks the main spill to target instead of chasing tiny fragments |
| **4. Euclidean Distance Transform** | Finds the deepest interior pixel inside the spill | Aims the drone at the thickest, safest part of the slick rather than an edge |
| **5. 3D Pinhole Ray Casting** | Projects a 2D image pixel onto the flat water plane | Uses camera focal length, zoom, altitude, and gimbal angles to find `(East, North)` meters |
| **6. WGS-84 GPS Conversion** | Converts local meter offsets into Latitude and Longitude | Produces real GPS coordinates for Folium maps and Pixhawk 6X waypoints |

---

## 1. From Raw Model Outputs to Pixel Probabilities

When **SegFormer-B2** processes an aerial image, it does not directly output "oil" or "water." Instead, it outputs **logits**, raw unscaled scores for each class at a reduced spatial resolution (typically $1/4$ of the input image size).

### 1A. Bilinear Interpolation (Resizing Back to Full Image Resolution)
To line up the model's predictions with the original drone photo, the low-resolution logit grid is scaled back up using **bilinear interpolation**. For any target pixel $(x, y)$, its value is a weighted average of the four nearest grid points $(x_1, y_1)$, $(x_2, y_1)$, $(x_1, y_2)$, and $(x_2, y_2)$:

$$f(x, y) \approx \frac{1}{(x_2 - x_1)(y_2 - y_1)} \begin{bmatrix} x_2 - x & x - x_1 \end{bmatrix} \begin{bmatrix} f(x_1, y_1) & f(x_1, y_2) \\ f(x_2, y_1) & f(x_2, y_2) \end{bmatrix} \begin{bmatrix} y_2 - y \\ y - y_1 \end{bmatrix}$$

### 1B. Softmax (Converting Logits to `0.0–1.0` Probabilities)
Next, the **Softmax** function turns the raw logits $z_{i,j,0}$ (water) and $z_{i,j,1}$ (oil) at pixel $(i, j)$ into clean probabilities that add up to $1.0$:

$$P(\text{oil}_{i,j}) = \frac{e^{z_{i,j,1}}}{e^{z_{i,j,0}} + e^{z_{i,j,1}}}$$

Comparing $P(\text{oil}_{i,j})$ against a confidence threshold (for example, $0.5$) produces a raw binary mask where oil pixels equal `1` and water pixels equal `0`.

---

## 2. Cleaning the Mask with Morphological Opening

Raw neural network masks often contain single-pixel false alarms from sun glare, boat wakes, or wave crests. Before measuring the spill, the mask is cleaned using **morphological opening** with a small structuring element $B$ (such as a $5 \times 5$ disc or kernel):

$$M_{\text{clean}} = (M \ominus B) \oplus B$$

* **Erosion ($M \ominus B$)**: Shrinks white oil regions slightly around all edges. Any isolated speckle smaller than the kernel disappears completely.
* **Dilation ($\oplus B$)**: Grows the surviving main oil regions back out to restore their original size and smooth jagged boundaries.

---

## 3. Isolating the Main Spill & Computing Polygon Area

An aerial frame may contain one large oil slick alongside smaller trailing patches. Extracting connected outer contours $\{C_1, C_2, \dots, C_m\}$ and selecting the contour with the largest enclosed area ensures the UAV targets the primary spill:

$$C_{\text{main}} = \arg\max_{C_k} \text{Area}(C_k)$$

### Green's Theorem / Shoelace Formula
Once a closed contour has ordered vertices $(x_0, y_0), (x_1, y_1), \dots, (x_{N-1}, y_{N-1})$ with $(x_N, y_N) = (x_0, y_0)$, its area is computed using the **Shoelace Formula** (the discrete form of Green's Theorem):

$$A = \frac{1}{2} \left| \sum_{i=0}^{N-1} \left( x_i y_{i+1} - x_{i+1} y_i \right) \right|$$

* When $(x_i, y_i)$ are pixel coordinates, $A$ gives the spill area in **pixels**.
* When each contour vertex is projected onto the water plane in meters first, $A$ gives the real-world surface area of the oil spill in **$\text{m}^2$**.

---

## 4. Finding the Best Sampling Spot (Euclidean Distance Transform)

Aiming a drone at the geometric center of mass (centroid) of a crescent- or L-shaped oil spill can accidentally place the target in clean water outside the slick. Aiming near an edge is also risky because wind and waves shift thin boundaries.

Instead, [`mathstuff.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/mathstuff.py) uses the **Euclidean Distance Transform (EDT)**. For every interior oil pixel $\mathbf{p} = (u, v)$, EDT computes the straight-line distance to the nearest non-oil background pixel $\mathbf{b}$:

$$D(\mathbf{p}) = \min_{\mathbf{b} \notin \text{Oil}} \|\mathbf{p} - \mathbf{b}\|_2 = \min_{\mathbf{b} \notin \text{Oil}} \sqrt{(u - u_b)^2 + (v - v_b)^2}$$

Selecting the global maximum:

$$\mathbf{p}^* = \arg\max_{\mathbf{p} \in \text{Oil}} D(\mathbf{p})$$

places the target at the **center of the largest circle that fits completely inside the oil spill**—maximizing the safety margin from clean water in every direction.

---

## 5. Projecting a 2D Pixel onto the Water Plane (3D Ray Casting)

To find where a target pixel $(u, v)$ sits on the water surface, the camera is modeled as a **3D pinhole camera** floating at altitude $h$ above a flat horizontal water plane.

### 5A. Pixel Coordinates to a 3D Camera Ray
Using the image center $(c_x, c_y) = (W/2,\ H/2)$ and focal length in pixels $f(z)$ (scaled by optical/digital zoom factor $z$), pixel $(u, v)$ defines a 3D direction vector pointing out of the lens:

$$\mathbf{r}_{\text{cam}} = \begin{bmatrix} \frac{u - c_x}{f(z)} \\ \frac{v - c_y}{f(z)} \\ 1 \end{bmatrix}$$

When horizontal and vertical fields of view $\mathrm{FOV}_x, \mathrm{FOV}_y$ are known, $f_x = \frac{W}{2 \tan(\mathrm{FOV}_x / 2)}$ and $f_y = \frac{H}{2 \tan(\mathrm{FOV}_y / 2)}$.

### 5B. Rotating into the World Frame (East-North-Up)
The camera ray is rotated from the gimbal/camera coordinate system into the real-world **East-North-Up (ENU)** frame using the drone's heading (yaw $\psi$) and gimbal pitch ($\theta$) and roll ($\phi$) (or attitude quaternion $\mathbf{q}$):

$$\mathbf{d}_{\text{world}} = \mathbf{R}(\psi, \theta, \phi)\, \mathbf{r}_{\text{cam}} = \begin{bmatrix} d_E \\ d_N \\ d_U \end{bmatrix}$$

### 5C. Intersecting the Ray with the Water Surface
Starting from the drone's position $\mathbf{p}_{\text{drone}} = (0, 0, h)$ in local ENU meters, points along the camera ray follow:

$$\mathbf{p}(t) = \begin{bmatrix} 0 \\ 0 \\ h \end{bmatrix} + t \begin{bmatrix} d_E \\ d_N \\ d_U \end{bmatrix}$$

Because the water surface sits at $z = 0$ (and the camera looks downward so $d_U < 0$), solving $h + t\, d_U = 0$ gives the distance multiplier $t$:

$$t = -\frac{h}{d_U} \quad (t > 0)$$

Multiplying $t$ by the horizontal ray components gives the exact ground offsets in meters East and North of the drone:

$$\Delta E = t \cdot d_E, \qquad \Delta N = t \cdot d_N$$

> **Practical Guardrail:** If the gimbal pitches near or above the horizon ($d_U \ge 0$), the ray never hits the water plane ($t \le 0$). [`mathstuff.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/mathstuff.py) filters out rays at or above the horizon so shallow-pitch edge pixels do not produce invalid projections.

---

## 6. Converting Ground Meter Offsets to WGS-84 GPS Coordinates

Once `ΔE` and `ΔN` are known in meters relative to the UAV's GPS position `(lat₀, lon₀)` (in degrees), small-distance geodetic conversion using Earth radius `R_earth ≈ 6,378,137 m` yields the target's latitude and longitude:

```math
\mathrm{lat}_{\mathrm{target}} = \mathrm{lat}_0 + \left(\frac{\Delta N}{R_{\mathrm{earth}}}\right) \frac{180}{\pi}
```

```math
\mathrm{lon}_{\mathrm{target}} = \mathrm{lon}_0 + \left(\frac{\Delta E}{R_{\mathrm{earth}} \cos\!\left(\mathrm{lat}_0 \cdot \frac{\pi}{180}\right)}\right) \frac{180}{\pi}
```

- **Why `cos(lat₀)` is in the longitude formula:** Lines of latitude stay a constant distance apart from the equator to the poles, whereas lines of longitude converge toward the poles. Dividing by `cos(lat₀)` accounts for East-West narrowing at higher latitudes.
- **Where these coordinates go next:** [`mathstuff.py`](https://github.com/JordanChrestensen/MachineLearningOil/blob/main/mathstuff.py) plots `(lat_target, lon_target)` and the projected spill polygon onto an interactive **Folium** satellite map, and the onboard Jetson pipeline uses the same coordinates to generate MAVLink guided-mode waypoints for the **Pixhawk 6X**.