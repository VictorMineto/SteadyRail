# SteadyRail · Video stabilization on CPU

An offline video stabilizer that estimates camera motion from tracked corners and smooths the camera path while preserving a deliberate pan.

![Synchronized animation of a train crossing a lakeside station. The left view shakes; the right view keeps the station steadier.](assets/comparison.gif)

Watch the station roof as the train passes. Both panels show the same instant at the same magnification. The left panel uses the output crop for a fair comparison. The animation plays at 12 fps; the pipeline processes all 24 frames per second of source footage offline.

### How much shake does it remove?

On the station sequence, stabilization reduces landmark trajectory error by **53.5%**, from **7.19 to 3.34 px**, and retains **80.7%** of the original image area. The second sequence uses the same camera motion and a large moving foreground object.

| Synthetic shot | Input RMSE | Stabilized RMSE | Area retained | Rejected frame pairs |
| --- | ---: | ---: | ---: | ---: |
| Station with passing train | 7.19 px | **3.34 px** | 80.7% | 0 / 107 |
| Close freight wagon | 7.19 px | **8.39 px** | 80.7% | 0 / 107 |

![Horizontal camera displacement over time. In the station shot the stabilized path follows the intended pan; the wagon pulls the estimate off course.](assets/trajectory.png)

**Measurement.** Each 480 × 272 shot contains 108 frames. A seeded generator adds translation and rotation to a known constant-speed pan. Nine fixed background landmarks span the image interior. At every frame, we compare their corrected positions with their positions under the intended pan, then take the root mean squared Euclidean distance across frames and landmarks. Scores use source pixels before the common crop and resize. Retained area is the valid crop area divided by the input area. These are controlled synthetic measurements; performance on real footage is unmeasured. [Full-precision results](assets/benchmark.json)

### Run it on a video

From the repository root, using Python 3.12:

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
python -m steadyrail input.mp4 output.mp4 --sigma 0.25
```

Use a single continuous shot with even dimensions and a constant frame rate. The output is a silent MP4 at the input dimensions and frame rate. The command prints frame count, tracking rejections and retained area. Smaller smoothing widths preserve faster intentional movements. Larger widths smooth over longer intervals and can require a tighter crop. The output path is replaced after rendering completes.

### From corners to a stable camera path

1. **Register adjacent frames.** Detect Shi–Tomasi corners and track them with pyramidal Lucas–Kanade optical flow. Reject tracks whose forward–backward error exceeds 1.5 px.
2. **Estimate global motion.** Fit a similarity transform with RANSAC and a 2 px reprojection threshold. Keep rotation and refit translation on the inliers to avoid accumulating scale drift. A pair with fewer than eight inliers or less than 45% consensus contributes an identity step.
3. **Filter the trajectory.** Compose rigid transforms in time order. Smooth the image-centre coordinates and unwrapped angle using a centred Gaussian, with odd reflection at the endpoints to preserve constant velocity. The correction maps each estimated pose onto its smoothed target.
4. **Render a common field of view.** Find a centred crop whose four corners back-project into every source frame. Apply the correction, crop, and resize. The two-pass implementation streams the frames and stores one pose per frame. The centred filter requires future frames.

### When a strong consensus is wrong

![Tracked points on the close freight wagon. Green dots identify RANSAC inliers; red dots identify outliers.](assets/foreground-tracks.png)

On the passing wagon, most trackable corners move with the foreground. RANSAC finds a consistent transform for that object, and the background trajectory error **increases by 16.8%**. All 107 frame pairs pass the acceptance check. Green points show the consensus on one frame; red points are rejected tracks. This illustrates why an inlier count alone cannot identify camera motion. Strong parallax, rolling shutter, scene cuts and zoom also fall outside the rigid single-shot model.

### Reproduce the experiment

```bash
python -m pip install -r requirements-demo.txt
python -m demo.build
python -m unittest discover -s tests -v
```

The benchmark draws its own railway scene and needs no external footage. It encodes the synthetic inputs as MP4, decodes them through the same stabilization function as the CLI, and regenerates the figures, animation and JSON in `assets/`. The source and stabilized clips, plus per-frame error CSVs, appear in `runs/`. Small differences across codecs and OpenCV builds are possible.

| Code | Responsibility |
| --- | --- |
| [motion.py](steadyrail/motion.py) | Feature tracking, robust rigid registration, path smoothing and valid crop |
| [video.py](steadyrail/video.py) | Two-pass decoding and MP4 export |
| [scene.py](demo/scene.py) | Original illustration, independent object motion and ground-truth camera transforms |
| [build.py](demo/build.py) | End-to-end benchmark, landmark error, trajectories and synchronized animation |
| [tests](tests/) | Known transforms, angular wrapping, crop validity, absent texture, CLI rendering and output integrity |
