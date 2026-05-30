# RealSense Segmenter

Real-time object segmentation and classification for an Intel RealSense D435i.

The app reads aligned RGB and depth frames, runs an Ultralytics YOLO segmentation
model on the RGB image, and overlays:

- instance masks
- bounding boxes
- class labels
- confidence scores
- median object distance from the depth mask

## Nix Setup

From this directory:

```bash
nix develop
```

Then run the app inside the shell:

```bash
realsense-segmenter
```

Or run it directly through the flake:

```bash
nix run
```

Build the packaged app:

```bash
nix build
./result/bin/realsense-segmenter
```

If this project is inside a Git checkout, Nix flakes only see files that are
tracked or staged. After creating or changing files, run this before `nix run`
or `nix build`:

```bash
git add realsense-segmenter
```

## Camera Setup

Connect the D435i over USB 3. The Nix shell includes `librealsense`, which
provides RealSense utilities. You can verify the camera with:

```bash
nix develop -c realsense-viewer
```

On Linux, device access still depends on system udev rules. If the camera is not
visible, install the RealSense udev rules on the host system from Intel's
`librealsense` package.

The first model run downloads the default `yolov8n-seg.pt` weights if they are
not already present. The model cache lives outside the Nix store.

## Run Options

Useful options:

```bash
realsense-segmenter --confidence 0.45
realsense-segmenter --device cpu
realsense-segmenter --device 0
realsense-segmenter --classes 0 56 57
realsense-segmenter --save-dir snapshots
realsense-segmenter --no-depth
realsense-segmenter --frame-timeout-ms 10000 --max-frame-timeouts 6
```

If frame capture times out, first make sure no other RealSense client is using
the camera. If depth is the stream that is stalling, `--no-depth` runs RGB-only
segmentation without distance labels.

With `nix run`, pass app arguments after `--`:

```bash
nix run . -- --confidence 0.45 --device cpu
```

Controls:

- `q` or `Esc`: quit
- `s`: save a screenshot when `--save-dir` is set

## Python Setup Without Nix

Nix is the intended setup, but a virtual environment also works:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

## Model Notes

The default model is small and fast. For better masks, use a larger segmentation
model:

```bash
realsense-segmenter --model yolov8s-seg.pt
realsense-segmenter --model yolov8m-seg.pt
```

The classifier labels come from the segmentation model. With the default YOLO
weights, labels are COCO object classes.
