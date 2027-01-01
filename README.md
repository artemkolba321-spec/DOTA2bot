# DOTA2bot

An experimental, screen-first Dota 2 research project. The long-term goal is to build an AI agent that can perceive the game through screenshots, understand game state, and learn decision-making across heroes.

## Current status

**Milestone 1: full-screen capture and raw dataset collection (observation only).**

The prototype can preview a selected monitor or record full-resolution screenshots as lossless PNG files. It does not send mouse or keyboard input, interact with Dota 2, inspect game memory, or play matches.

## Requirements

- Python 3.10+
- Windows, Linux, or macOS
- A desktop session for screen capture

## Setup

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
pip install -e .
```

**Linux / macOS**
```bash
source .venv/bin/activate
pip install -e .
```

## Run

List available monitors:

```bash
python -m dota_ai --list-monitors
```

Start the preview:

```bash
python -m dota_ai --monitor 1
```

Press `q` in the preview window to exit. Press `s` to save a screenshot under `screenshots/`.

## Collect a raw dataset

Start Dota 2, choose the monitor displaying the game, then run:

```bash
python -m dota_ai --record --monitor 1 --fps 1
```

For two frames per second:

```bash
python -m dota_ai --record --monitor 1 --fps 2
```

Stop recording with `Ctrl+C`. Each run creates a separate timestamped folder under `datasets/raw/` containing:

- `frame_0000001.png`, `frame_0000002.png`, ... — full-screen, full-resolution, lossless frames. Images are not cropped or resized.
- `frames.jsonl` — one metadata record per frame, including capture time, monitor, image dimensions, and target FPS.

The collector supports 0.1–10 FPS. Start with 1 FPS and a short test session, because full-resolution PNG recordings can consume disk space quickly. The collector does not capture audio or inject input.

On macOS, grant screen-recording permission to the terminal or Python application if prompted.

## Annotation workflow (next milestone)

1. Review the raw frames and remove unusable or redundant samples.
2. Import selected images into an annotation tool such as CVAT.
3. Annotate visible objects and UI elements; mark uncertain or occluded objects as uncertain rather than guessing.
4. Review annotations before adding them to the approved training dataset.
5. Split train/validation/test data by match or recording session, not by random neighboring frames.

The original full-screen images remain the source of truth. Cropped regions (such as the minimap) can be derived later without discarding the full frame.

## Roadmap

1. Full-screen capture and raw dataset collection.
2. Annotation and quality-control workflow.
3. HUD and minimap perception.
4. Hero, unit, and ability recognition.
5. Game-state representation and decision logic.
6. Controlled experiments in local lobbies / bot matches.
7. Expand hero support incrementally.

## Project principles

- Observation first; no automated game input in the initial prototype.
- Use only information visible on the captured screen during play.
- Keep perception, decision-making, and control as separate modules.
- Test changes before enabling new capabilities.
- Respect Dota 2 / Steam rules and use local, permitted test environments.
