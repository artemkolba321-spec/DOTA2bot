# DOTA2bot

An experimental, screen-first Dota 2 research project. The long-term goal is to build an AI agent that can perceive the game through screenshots, understand game state, and learn decision-making across heroes.

## Current status

**Milestone 1: screen capture (observation only).**

The current prototype captures a selected monitor and can display a live preview. It does not send mouse or keyboard input, interact with Dota 2, or play matches.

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
pip install -r requirements.txt
```

**Linux / macOS**
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

List available monitors:

```bash
python -m dota_ai --list-monitors
```

Start the preview (monitor indexes are reported by the command above):

```bash
python -m dota_ai --monitor 1
```

Press `q` in the preview window to exit. Press `s` to save a screenshot under `screenshots/`.

On macOS, grant screen-recording permission to the terminal or Python application if prompted.

## Roadmap

1. Reliable screen capture and configuration.
2. HUD and minimap perception.
3. Hero, unit, and ability recognition.
4. Game-state representation and decision logic.
5. Controlled experiments in local lobbies / bot matches.
6. Expand hero support incrementally.

## Project principles

- Observation first; no automated game input in the initial prototype.
- Keep perception, decision-making, and control as separate modules.
- Test changes before enabling new capabilities.
- Respect Dota 2 / Steam rules and use local, permitted test environments.
