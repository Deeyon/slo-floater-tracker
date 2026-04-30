# SLO Floater Tracker

## Setup (python 3.14 compatible)

### 1. Create and activate a virtual environment within the root directory

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install requirements

```powershell
pip install -r requirements.txt
```

### 3. Setup with cuda (optional)

```powershell
pip uninstall torch torchvision -y
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

## Running

### 1. Create a json file for the pipeline in FloaterTracker/experiment_config.

Existing json:
- DinoEMASegmentation.json
- simple.json

For DinoEMASegmentation, set the "path" for "vis" under "floater_log_tracker"

### 2. Prepare h5 file containing the images

### 3. Run the program

in the FloaterTracker directory, To run the DinoV3 segmentation method, run

```powershell
python .\run.py  "C:\Users\km\Downloads\SLOStream_5_2025.03.18-16.43.47.8556482_0000.h5" --config "experiment_config\DinoEMASegmentation.json"
```

replacing the h5 path with your h5 file, and the DinoEMASegmentation.json with your json for other methods



