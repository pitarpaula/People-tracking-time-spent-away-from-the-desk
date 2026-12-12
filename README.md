# People tracking: time spent away from the desk

This project tracks 6 people in an office video and measures how long each one is away from their desk.

| Color                           | Meaning                                                                    |
| ------------------------------- | -------------------------------------------------------------------------- |
| **Green** box on the person     | the person is at their desk                                                |
| **Red** box on the person       | the person left the desk but is still visible in the frame (+ timer)       |
| **Yellow** box on the desk area | the person is out of the frame (+ timer)                                   |
| **Gray** box on the desk area   | desk not identified yet (first 10 s, the person has not been detected yet) |

## Example output

Frames from `output/annotated.mp4`. The panel in the top-left corner shows each person's current state, total time away and number of absences. The labels are in Romanian: _la birou_ = at desk, _plecat_ = left, _lipsa_ = missing, _ascuns_ = hidden.

**t = 20 s: everyone is at their desk, except P5.** The centre desk has been empty since the start, so P5's timer is running (yellow). P6 sits behind the partition in the back right: only the top of his head is visible, so he is marked "hidden" and counted as present.

![Everyone at their desk except P5, whose desk is empty](docs/1_empty_desk.jpg)

**t = 45 s: P4 has left her desk but is still in the frame (red).** At ~39 s she put on the yellow hoodie and walked to the centre desk. The tracker keeps following her there and her timer keeps running. P5 sat down at ~36 s and is now green.

![P4 standing next to P5's desk, marked red with a running timer](docs/2_left_in_frame.jpg)

**t = 53 s: P6 leaves.** He stood up at ~48 s; once visible he is tracked and re-identified while he walks towards the camera (red).

![P6 walking away from his desk, marked red](docs/3_leaving.jpg)

**t = 58 s: P6 is out of the frame.** His box goes back to his desk area (yellow) and the timer keeps running until he comes back, or until the video ends.

![P6 out of frame, his desk area marked yellow](docs/4_out_of_frame.jpg)

**Timeline** (`output/timeline.png`): the state of every person over the whole video. Green = at desk, red = left but in frame, yellow = out of frame.

![Timeline of each person's state](docs/5_timeline.png)

**Report** (excerpt from `output/raport.txt`):

```
Pers.  Absente  Total absent  % absent     rosu   galben
P1           0          0.0s      0.0%     0.0s     0.0s
P2           0          0.0s      0.0%     0.0s     0.0s
P3           0          0.0s      0.0%     0.0s     0.0s
P4           1         19.5s     33.5%    19.5s     0.0s
P5           1         35.9s     61.5%     0.0s    35.9s
P6           1          9.4s     16.1%     5.4s     4.0s
```

`Absente` = number of absences, `rosu` / `galben` = time spent red (in frame) / yellow (out of frame).

---

## 1. Install Python (if it is not installed)

1. Download Python 3.12 from <https://www.python.org/downloads/>.
2. In the installer, check **"Add python.exe to PATH"**, then click _Install Now_.
3. Open a **new** PowerShell window and check:

```powershell
python --version
```

It should print `Python 3.12.x`. If Windows opens the Microsoft Store instead, Python is not on PATH. Re-run the installer and tick the PATH option, or use the `py` launcher (`py -3.12` instead of `python`).

## 2. First-time setup (once per laptop)

Open PowerShell **in the project folder** (in File Explorer: open the folder, type `powershell` in the address bar and press Enter). Then:

**a) Create a virtual environment** (an isolated Python just for this project):

```powershell
python -m venv venv
```

**b) Upgrade pip:**

```powershell
venv\Scripts\python.exe -m pip install --upgrade pip
```

**c) Install the dependencies** (takes a few minutes; PyTorch is a large download):

```powershell
venv\Scripts\python.exe -m pip install -r requirements.txt
```

**d) Check that everything is installed:**

```powershell
venv\Scripts\python.exe -c "import cv2, torch, ultralytics; print('OpenCV', cv2.__version__, '| torch', torch.__version__, '| ultralytics', ultralytics.__version__, '| GPU:', torch.cuda.is_available())"
```

You should see the three versions and `GPU: False` (or `True` if you set up a GPU).

> We call `venv\Scripts\python.exe` directly, so you never need to "activate" the environment.
> This also avoids the PowerShell error _"running scripts is disabled on this system"_ that `Activate.ps1` often triggers.

## 3. Run it

```powershell
venv\Scripts\python.exe desk_tracking.py
```

What happens:

1. The script picks the **only** video file in the folder (`.mp4/.avi/.mov/.mkv`). If there are several, pass one explicitly: `--video "my video.mp4"`.
2. A window opens and shows the annotated video live. Press **`q`** or **`Esc`** (or close the window) to stop early: the results up to that point are still saved.
3. Progress is printed in the terminal every 5 seconds of video.
4. At the end, a summary is printed and the results are written to `output/`.

**How long it takes:**

- **First run:** about **4–6 minutes on a typical laptop CPU**. YOLO runs on ~900 frames; that is the slow part.
- **Later runs:** a few seconds. The detections are cached in `output/detections_cache.pkl` and reused, as long as the video, model, tracker settings, `--imgsz`, `--conf` and `--stride` stay the same.

To run without the live window (faster, or on a machine without a display):

```powershell
venv\Scripts\python.exe desk_tracking.py --no-show
```

### Expected result for the current video

```
P1: 0 absente, total 0.0s
P2: 0 absente, total 0.0s
P3: 0 absente, total 0.0s
P4: 1 absente, total 19.5s
P5: 1 absente, total 35.9s
P6: 1 absente, total 9.4s
```

If you get the same numbers, the installation is correct.
(The terminal messages and output files are in Romanian: _absente_ = absences, _la birou_ = at desk, _plecat_ = left, _in afara cadrului_ = out of frame, _lipsa_ = missing.)

## 4. Output files (`output/`)

| File                   | Content                                                                       |
| ---------------------- | ----------------------------------------------------------------------------- |
| `annotated.mp4`        | the annotated video (boxes + panel with the timers), upscaled to 1280 px wide |
| `raport.txt`           | human-readable report: summary, every absence, log of every state change      |
| `absences.csv`         | one row per absence: person, left at (s), returned at (s), duration (s)       |
| `summary.csv`          | per person: number of absences, total time away, % of the video               |
| `timeline.png`         | chart of each person's state over time                                        |
| `debug_log.csv`        | raw state for every processed frame (for analysis/tuning)                     |
| `detections_cache.pkl` | cached detections (safe to delete; it is rebuilt on the next run)             |

## 5. Using another video

1. Put the new video in the project folder and remove/move the old one (or use `--video`).
2. Define the desk areas by drawing one rectangle on each seated person in the first frame:

   ```powershell
   venv\Scripts\python.exe select_desks.py
   ```

   Draw a box and press **Enter/Space** to confirm it; repeat for each person; press **Esc** when done.
   This overwrites `desks.json`, so make a copy first if you want to keep the current areas.

3. Optional, edit `desks.json` by hand:
   - a desk that is **empty at the start** needs nothing special: its owner is the first person who sits there for ≥ 1 s (until then they count as absent);
   - a person who is **at their desk but hidden** (e.g. only the top of the head shows above a partition, so the detector can't see them) gets `"hidden": true`; they count as present until they become visible.
4. Run with `--no-cache` the first time (a new video invalidates the cache anyway, so this is just a precaution).

## 6. How it works

1. **Detection:** YOLO11s, class `person`.
2. **Tracking:** BoT-SORT keeps a persistent ID for each person across frames.
3. **Camera motion:** SIFT + RANSAC homography between the reference frame and the current frame; the desk areas (defined on the first frame) are projected into every frame.
4. **Person ↔ desk association:** overlap between the detection and the desk area, plus appearance similarity (HSV histograms on horizontal stripes). An empty desk "adopts" its owner when someone sits there steadily.
5. **Re-identification:** when a person reappears with a new track ID, they are recognised by appearance and by plausible movement (nobody teleports).
6. **Missed detections:** if a seated person is not detected (e.g. hidden by a monitor) but their area looks the same as the last time they were seen (the camera is fixed), they still count as at the desk, for at most 10 s.
7. **State machine with debounce** (leaving is confirmed after 1.5 s, returning after 0.7 s) and the timers.

### Notes about the current video

- Real-time video (not a timelapse), ~58 s at 31 fps, low resolution (624×352).
- **P4** (blonde woman at the back) puts on a yellow hoodie at ~39 s and goes to the centre desk. She is tracked in the frame (red) until the end.
- **P5** (centre desk) is empty at the start. The man in blue walks around and sits down at ~35 s.
- **P6** (back right) is hidden behind a partition (only ~8 px of his head is visible) and cannot be detected while seated, so he is marked `"hidden": true`. He stands up at ~47.5 s and leaves the frame at the bottom.
- Time is measured in seconds of video.
