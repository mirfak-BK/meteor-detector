# meteor-detector

English | [日本語](README.md)

Finds meteors in night-sky videos and
- **cuts out video clips** of the meteors
- **makes still images** from the frames (lighten / mean / median composites, single frames, 16-bit TIFF supported)

Python + OpenCV, with a desktop app (PySide6) and a command line.

## Requirements

- A Mac (tested on Apple Silicon; Intel Macs should work too)
- [Homebrew](https://brew.sh) (setup.sh installs uv and ffmpeg)

## Setup (first time only)

```bash
git clone <URL of this repository> meteor-detector
cd meteor-detector
./setup.sh
```

This installs uv and ffmpeg with Homebrew and creates `.venv`.

## Launching the app (GUI)

- Double-click **`MeteorDetector.app`** in Finder (no Terminal window).
  You can move it to the Dock or the Applications folder (it runs the project folder recorded by setup.sh).
  - The app is not signed, so a warning may appear the first time. Right-click → "Open" → "Open".
  - Log for launch problems: `~/Library/Logs/MeteorDetector.log`
- From Terminal: `uv run meteor-gui`, or double-click `MeteorDetector.command`.

Open `MeteorDetector_Guide.html` in a browser for the full user guide and `Meteor_Shooting_Tips.html` for shooting tips
(Japanese: `MeteorDetector_使い方.html`, `流星動画撮影のアドバイス.html`).

### Language

The display language follows the Mac's language (Japanese if Japanese is first in the list, English otherwise).
Switch it in the "言語 / Language" menu; the change takes effect at the next launch. Command-line help and messages
use the same language (or set `METEOR_LANG=en` / `METEOR_LANG=ja`).

### Workflow

1. **Open a video** — the recording time is read from the sidecar XML in the same folder (`C0085M01.XML` etc.)
2. **Detect** — set the range (e.g. `3:00`–`15:30`), sensitivity and analysis resolution, then "Start Detection".
   Progress, time left and the number of meteors so far are shown; you can stop at any time
3. **Review** — check meteors with list thumbnails, the lighten-composite preview and the looping video preview,
   and check the ones to export. "Show rejected candidates" lets you pick up missed meteors
4. **Camera clock correction** — enter the offset in seconds, or the true time at one moment (video position) and press "Calculate"
5. **Export** — choose the output folder, clips/stills, **recording time display on/off**, format and time before/after.
   Files go to "output folder / date_filename" (default output folder `~/Movies/MeteorDetector`).
   The detection results (JSON) are saved too, so you can continue later with "Open Detection Results"
   - "Still image (lighten composite of all frames in the clip)": lighten-composites every frame in the same range as the clip
     (time before and after, including any train extension) (`_meteorNNN_full.tif` etc.). The meteor train shows too (command: `--full-still`)
   - "Export everything after detection without review" exports automatically when detection finishes
   - "Still image → video in one file": shows the lighten-composite still for some seconds (default 1), then the meteor clip
     (`_meteorNNN_combined.mp4`). Audio is delayed to match
   - "Join all meteors into one video": joins the exported videos (combined videos if any) in time order (`_all_meteors.mp4`)
   - "Join only the checked meteors into one video": joins only the checked meteors in time order into `<video>_<name>.mp4`
     (e.g. a compilation of bright meteors). Click a header such as "Brightness" to sort the list
   - "Circle meteors on the still": circles the detected meteor on the still of the combined video (faint meteors are easy to find).
     Shape "Ellipse" (around the start and end along the direction of travel; default) or "Rectangle".
     "Also on still image files" draws it on still files too. Color, opacity and width (automatic/px) can be chosen,
     and favorite settings saved. The preview (Still tab) shows the highlight immediately
   - "Extend the time after while a meteor train is visible": if light (a meteor train) stays on the path after the meteor,
     its duration is measured and the time after is extended to train + margin (default 2 s), up to a maximum (default 60 s).
     Meteors without a train, passing thin clouds and twinkling bright stars or planets do not extend it.
     Double-click "Time after" in the list to set seconds per meteor (command: `--train --train-margin 2 --train-max 60`)
   - Part of the meteors can be re-exported. File numbers (the "No." column) never change once assigned,
     so other meteors' files are never overwritten. The video of all meteors is rebuilt from all meteor videos in the output folder
   - When one meteor was detected as two or more pieces, select them with ⌘/shift and press "Merge selected into one meteor".
     The earlier number is kept; exported files under numbers no longer used are moved to the Trash after confirmation.
     "Check only selected" → export to remake it (merged meteors are always remade). "Undo merge" works until you quit
   - "Delete selected" (delete key): removes false detections such as landscape from the results and the saved JSON
     (the JSON before the change is kept in the "Previous versions" folder)
   - "Check by number…": enter export file numbers (e.g. 53, 85, 92-94) to check only those meteors
   - "Remove audio": exports silent videos (command: `--no-audio`)
6. **Batch** ("Batch" tab at the top right) — add videos or folders (e.g. `PRIVATE/M4ROOT/CLIP` on the SD card) and
   "Start Batch". All videos are detected and exported without review. Clock correction, if on, applies to all videos

Videos can be read directly from an SD card, but nothing is written onto the card (PRIVATE, DCIM, etc.).

### Stopping and resuming

| Task | How to stop | How to continue |
|---|---|---|
| Detection | "Stop" in the detection section | "Start Detection" again → "Continue" (same video and detection settings) |
| Export | "Stop" in the export section | Turn on "Don't remake exported files" and export again |
| Batch | "Stop" in the Batch tab | "Start Batch" again with "Skip finished videos" on |
| Command | Control + C | Run the same command again |

- Detection progress is saved to `…_detect_progress.json` in the output folder about every minute and when stopped,
  and removed when detection finishes. When stopped, the meteors found so far are listed
- Files being exported are written to temporary files such as `….part.mp4` and renamed only when complete,
  so stopping never leaves broken files
- Batch processing skips videos already exported and continues unfinished ones from the saved progress and missing files.
  Turn off "Skip finished videos" to remake everything with new settings

Before remaking existing files the app asks first. When overwriting, previous files are not deleted but moved to the Trash
(or the "Previous versions" folder in the output folder on drives without a Trash). The commands `meteor extract` / `run`
stop if files with the same names exist (`--overwrite` remakes them, `--skip-existing` keeps them).
When batch processing detects again, or `meteor detect` saves to the same JSON, the previous file is also moved to "Previous versions".

## Command line

```bash
uv run meteor info  samples/night.mp4
uv run meteor detect samples/night.mp4            # → output/night_events.json
uv run meteor extract output/night_events.json    # → clips (.mp4) + stills (.tif)
uv run meteor run samples/night.mp4               # both of the above
uv run meteor still samples/night.mp4 --start 120 --end 125 --mode max -o output/stack.tif
uv run meteor join a.mp4 b.mp4 c.mp4 --sort-time -o joined.mp4   # join any videos into one (--no-audio for silent)
```

In the app, the "Join Videos" tab at the top right adds and reorders any videos (meteors from other videos or nights too)
and joins them into one. Videos exported with the same settings are joined without re-encoding; mixed formats are
converted to match first.

The "Frame Composite" tab at the top right makes still images that composite every frame of the chosen videos
(a range can be given), one image per video or all videos in one image, by lighten, mean or median
(`<video>_lighten.tif` / `_mean` / `_median`; existing files get `_2` etc.).
The "Extract Frames" tab saves frames one by one as still images, at a regular interval (1 = every frame) or at given times
(`<video>_f000123.tif`).

Main detection parameters: `--sigma` (sensitivity; lower is more sensitive), `--min-line` (minimum segment length),
`--min-extent` (minimum length of the whole meteor; both for a 35mm lens, about 14 / 34 for 20mm — the app's
"Lens focal length" → "Match lengths" converts them), `--max-frames` (rejects long-lasting trails = satellites/aircraft),
`--mask` (mask image with the landscape in black).
In the app, "Mask" → "Draw / Edit…" in the detection section lets you paint the excluded area over the video frame
(saved in the "Mask" folder of the output folder and used by batch processing too).

## Speed (hardware decoding, parallel processing)

- ffmpeg reads the video already downscaled and in grayscale (hardware decoding with VideoToolbox on a Mac).
  Without ffmpeg, OpenCV is used
- The video is split into sections of about 30 seconds that are detected in several processes at once. Number of workers:
  "Parallel workers" in the GUI / `--workers` (0 = automatic: half the CPU cores, up to 4). Progress is saved per section,
  so after stopping, finished sections are skipped
- Frame numbers follow the video timestamps (number = time × fps)
- Reading method: "Software", "Hardware (VideoToolbox)" or "Hardware + GPU scaling"
  ("Reading method" in the GUI / `--hwaccel`). The fastest method depends on the Mac and the video, so measure it with bench first
- This command measures each reading method × number of workers and saves the fastest setting,
  which "Automatic" in the GUI and commands then uses (`--no-save` to not save):

```bash
uv run meteor bench '/Volumes/…/C0085.MP4'
```

## Recording time display

If a sidecar XML (Sony: `C0085M01.XML` etc.) is in the same folder as the video, the recording time
(e.g. `2026-12-12 22:44:54.18 JST`) is burned into every frame at the bottom of the clips
(moved to the bottom left, bottom right, top, etc. when it would overlap the meteor or the highlight).
The text is drawn in Python because Homebrew's ffmpeg may lack drawtext.
The time is the XML `CreationDate` (recording start, to the second) + the time elapsed in the video.
Each meteor's `start_time` is also in the results JSON.
Use `--no-timestamp` to hide it and `--font /path/to/font.ttf` to change the font.

Process many videos or an SD card without review:

```bash
uv run meteor batch /Volumes/Untitled/PRIVATE/M4ROOT/CLIP -o ~/Movies/MeteorDetector --clock-offset 12.3
```

Also make combined still → video files and a video joining all meteors:

```bash
uv run meteor batch /Volumes/Untitled/PRIVATE/M4ROOT/CLIP --combined --still-sec 2 --digest
```

Circle meteors on the still of the combined video (ellipse by default; `--box-shape rect` for a rectangle):

```bash
uv run meteor batch /Volumes/Untitled/PRIVATE/M4ROOT/CLIP --combined --box --box-color "#5AC8FA" --box-opacity 0.5 --box-width 12
```

When the camera clock is off:

```bash
uv run meteor run video.MP4 --clock-offset 12.3                  # true time = camera time + 12.3 s
uv run meteor run video.MP4 --true-time 22:45:06.50 --at 184.18  # calculated from the true time at 184.18 s into the video
```

## Layout

```
src/meteor_detector/
  gui.py        desktop app (meteor-gui)
  batch.py      batch processing (finding videos, output folders, detect → export, skipping finished videos)
  checkpoint.py saving and resuming detection progress (per section)
  stamp.py      drawing the recording time and meteor highlights
  train.py      measuring meteor trains and extending the time after
  cli.py        command line (meteor ...)
  video.py      video reading (ffmpeg / VideoToolbox, OpenCV as fallback)
  detect.py     meteor detection (brightening difference → threshold → Hough transform → event merging)
  extract.py    clip extraction (ffmpeg)
  still.py      still image compositing and saving
  models.py     event data structures, JSON input/output
  meta.py       reading the sidecar XML (recording time, timecode, camera model)
  i18n.py       display language and translation (en.py holds the English strings)
tests/          tests with synthetic videos
samples/        test videos (not in git)
output/         output (not in git)
```

## License

[MIT License](LICENSE). The libraries used (OpenCV: Apache 2.0; NumPy, tifffile, click: BSD;
Pillow: MIT-CMU; tqdm: MIT/MPL 2.0; PySide6: LGPL v3) are under their own licenses.
ffmpeg is not bundled; the one installed on your system is used.
