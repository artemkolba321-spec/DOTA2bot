# Semi-automatic dataset labeling

This workflow captures full-screen Dota 2 frames and creates **provisional** YOLO labels
using an already trained Dota-specific checkpoint. It does not send input to the game
and does not read game memory.

## 1. Prepare a seed detector

A model cannot generate useful Dota-specific labels from nothing. First download a public
Dota 2 object-detection dataset in YOLO format and train the first detector.

A useful candidate is the Roboflow Universe project by XuTPoBaH4uKs Workspace. Its
published project card lists 909 images and six classes:
creep_ally, creep_enemy, hero_ally, hero_enemy, tower_ally, tower_enemy.

Project index: https://universe.roboflow.com/xutpobah4uks-workspace

Open the dota project, select a dataset version, and export it in YOLOv8 format.
Place the downloaded dataset under Dataset/dota/ and check that
Dataset/dota/data.yaml exists. Inspect the class names in that YAML before training.
The public set is a seed only; check its license and annotations before reuse.

Install training/inference dependencies:

    python -m pip install -r requirements-training.txt

Train the seed detector. Use the actual path to the downloaded YAML:

    python train.py --data Dataset/dota/data.yaml --model yolov8n.pt --epochs 100 --imgsz 960 --batch 4 --device 0 --name dota2_seed_v1

On a machine without a working CUDA-enabled PyTorch install, use --device cpu
and reduce --batch to 1 or 2.

## 2. Capture and auto-label while playing

Start Dota 2 in borderless/windowed mode, identify the monitor number, then run:

    python -m dota_ai --list-monitors
    python semi_auto_label.py --source screen --model runs/detect/dota2_seed_v1/weights/best.pt --monitor 1 --fps 1 --imgsz 960 --conf 0.30

The script saves full-resolution source frames, YOLO-format text labels, annotated
previews, class names, and a JSONL manifest into a new folder under
datasets/pseudo/. Stop with Ctrl+C. Start with 1 FPS; raise the rate only after
checking GPU load, frame rate, and disk usage.

To process an existing recording instead:

    python semi_auto_label.py --source datasets/raw/SESSION_ID --model runs/detect/dota2_seed_v1/weights/best.pt

## 3. Review before training

**Never train directly on unreviewed pseudo-labels.** The manifest marks every frame as
needs_review; empty detections are specifically marked
needs_review_no_detections, because an empty prediction may mean the model missed
objects rather than that the image contains no objects.

Inspect the images alongside previews/ and correct labels in an annotation tool such
as CVAT. Check for both false positives and missed objects. Keep all raw frames unchanged.
Only move approved images and corrected labels into the clean dataset.

Split by match/recording session (not by adjacent frames) into train/validation/test
before retraining. Keep a separate untouched test set to measure whether the detector
actually improves.

## Output layout

    datasets/pseudo/<session>/
      images/       # original full-resolution frames
      labels/       # provisional YOLO txt files, normalized xywh
      previews/     # rendered prediction overlays for quick review
      classes.txt
      session.json
      manifest.jsonl

The model's own class IDs and names are used, so the seed dataset's class order is
preserved. Do not mix models with different class maps in one pseudo-label session.
