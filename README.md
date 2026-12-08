# Blink kinematics from eyelid traces

Python method to extract blink features from stimulus-aligned eyelid-closure traces
(for example startle-blink measurements). Developed during my master's research.
This repository contains the method only: no study data.

## What it does
Per trial:
1. **Baseline correction**: median of the pre-stimulus period.
2. **Peak detection**: first blink peak after stimulus onset (`scipy.signal.find_peaks`).
3. **Blink start**: threshold crossing at 10% of the amplitude, with linear interpolation.
4. **Kinematics**: amplitude, peak latency, time-to-peak and peak velocity (first derivative).
5. **Classification**: peak inside a response window (e.g. 80-180 ms) or a late blink.

## Run
```bash
pip install numpy scipy
python blink_kinematics.py
```
The demo runs the method on synthetic eyelid traces.

## Use on your own data
```python
from blink_kinematics import blink_measures, BlinkConfig
features = blink_measures(t_ms, trace, BlinkConfig(response_window=(80, 180)))
```
