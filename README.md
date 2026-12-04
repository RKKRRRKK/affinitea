# Affinitea

Fast converter from Nikon raw files (NEF, tested with the D750) to full-quality 16-bit TIFF, with a Lightroom-style editor and tethered shooting for focus stacks.

## Use it

Double-click **`Affinitea`** in this folder. You can also drag NEF files or folders onto the shortcut.

1. Drop NEF files or folders onto the window, or use **Add files… / Add folder…**. Folders are searched recursively.
2. Choose where to save. The default is a `TIFF` folder next to the NEF files.
3. Press **Convert**. **Open folder** takes you to the results.

The app remembers your choices. If some TIFFs already exist, it asks whether to overwrite or skip them.

If you move this folder or set up a new PC, run `setup.bat` again. It needs Python 3.10 or newer. The program's private environment lives in `%LOCALAPPDATA%\NEF2TIF`, outside OneDrive.

## What you get

- **16 bits per channel, full resolution** (6016 × 4016 on the D750). The 12- or 14-bit raw data fits without losing any levels.
- **No lossy compression.** "None" is the fastest. "ZIP" is lossless Deflate with a predictor and makes files about 25% smaller.
- **Look:** "Camera" (default) reproduces NX Studio's default rendering: the brightness and contrast curve plus Nikon's color tweak, measured from NX Studio conversions of these NEFs. On photos not used for fitting it is within 3.7/255 of NX Studio on average. "Neutral" is the flat, unrendered data, which looks about 1.3 stops darker in the midtones. Use it if you want to grade everything yourself.
- **Nikon's official frame**: 6016 × 4016, the same as NX Studio and Lightroom.
- **Camera white balance (as shot)**, Adobe's D750 color matrix, and highlights clipped to clean white instead of turning pink.
- **RCD demosaicing**, the default algorithm in darktable and RawTherapee. It gives sharp detail without maze or zipper artifacts.
- **Color space:** sRGB (default), Adobe RGB or ProPhoto RGB, with an **ICC profile embedded** so editors show the colors correctly.
- **EXIF is kept**: camera, date, exposure, ISO, focal length and so on, plus GPS when present. Nikon stores lens details in its private maker notes, which are not copied. Portrait shots are rotated upright.

The output matches LibRaw's own 16-bit pipeline at 52.9 dB PSNR, with per-channel brightness within 0.02%. The only differences are in demosaic detail.

## Edit tab (Lightroom-style editing)

Switch to the **Edit** tab to adjust photos and export them as TIFF or JPEG. There is no catalogue: use **Open…** or **Add folder…**, or drop files onto the window. NEF, TIFF (8- or 16-bit, sRGB/Adobe RGB/ProPhoto, read from the embedded profile) and JPEG are supported. Several files can be open at once in the filmstrip. Each photo keeps its own settings until you close the app.

- **Basic:** Profile (Camera / Neutral, raw only), white balance (As Shot, Auto, Lightroom's presets for raw, eyedropper), Temp, Tint, Exposure, Contrast, Highlights, Shadows, Whites, Blacks, Texture, Clarity, Dehaze, Vibrance, Saturation.
- **Detail:** Sharpening (Amount, Radius, Detail, Masking) and Noise Reduction (Luminance, Color).
- **Effects:** Post-crop vignetting (Amount, Midpoint).
- **Live histogram** with clipping triangles. Click a triangle, or press **J**, to show clipped areas on the photo. Hover over the photo to read R/G/B values.
- **Alt while dragging a slider** shows its diagnostic view:

  | Slider | Alt view |
  |---|---|
  | Exposure, Highlights, Whites | Highlight clipping (black = fine, colour = that channel clips, white = all clip) |
  | Shadows, Blacks | Shadow clipping (white = fine) |
  | Contrast | Both kinds of clipping |
  | Temp, Tint | Colour exaggerated 4×, so casts are easy to see |
  | Texture, Clarity / Dehaze | The detail each one boosts / the haze map |
  | Vibrance, Saturation | Saturation map; orange = pushed out of gamut |
  | Sharpening Amount, Luminance NR | Greyscale |
  | Sharpening Radius, Detail / Masking | The sharpening edges / the mask (white = sharpened) |
  | Color NR | Colour noise only |

- **Before / After** button or **\**. **Reset** resets everything. Double-click a slider's name to reset that slider. Click a value to type it.
- While you drag, the preview is drawn at reduced resolution for speed and sharpens to full quality when you let go.
- **Zoom:** click the photo for 100 % at that spot. Drag to pan, click again to fit. **Z** toggles.
- **Copy / Paste / Sync to all…** settings between photos. Undo with **Ctrl+Z**, redo with **Ctrl+Y**.
- **Export…** (Ctrl+Shift+E): this photo or all photos, as **16-bit TIFF** or **JPEG**, in **sRGB, Adobe RGB or ProPhoto RGB**. This gives the same choices as the Convert tab, plus your edits. TIFF can be uncompressed or ZIP. JPEG has a quality setting. Files go to a `TIFF`/`JPG` folder next to the originals or a folder you choose, can be resized to a maximum long edge, and keep the camera EXIF/GPS and an embedded ICC profile. With no edits, a NEF exported this way matches the Convert tab's output.

Other keys: **W** eyedropper, **←/→** previous/next photo, **↑/↓** over a slider nudges it (hold Shift for ×5).

Raw files are developed from the sensor data with highlight headroom kept, so Highlights and Whites can bring back detail in bright clouds. White balance on raw files uses kelvin and tint. With every setting at zero, a NEF looks the same as the "Camera" look of the converter. TIFF and JPEG files use relative Temp/Tint (−100…+100), as in Lightroom.

Not included yet: crop and straighten, tone curve, HSL, lens corrections, and saving edits between sessions.

## Photograph tab (tethered shooting and focus stacking)

Control the camera over USB (built and tested with the D750) and shoot focus stacks for Zerene Stacker. No drivers or extra software are needed: the app talks to the camera through Windows' own camera driver, the same way digiCamControl does. The camera is only contacted while this tab is open. Leaving the tab turns live view off.

1. Connect the camera with USB and switch it on. The tab finds it by itself and starts live view.
2. **Focus:** use the **◀ 500 … 500 ▶** buttons (hold one to keep moving), the **mouse wheel** over the picture, or the **← →** keys. These move 10 steps, 100 with Shift and 500 with Ctrl. **Click the picture** to focus there: the box turns amber while the app searches (2–4 s, Esc stops) and the position counter is kept, so Start and End stay valid. **Shift+click** only moves the box. **Fit / 3× / 6× / 1:1 / 2:1** under the picture magnify live view around the focus point. **Autofocus** focuses in the box the same way.
   **Show** aids under the picture: **Peaking** (**P**) paints the sharpest edges red, so you can see which slice is in focus while you set Start and End; the button next to it sets its sensitivity (**Low / Med / High**). **Clipping** (**Z**) puts zebra stripes on blown highlights, and **Grid** (**G**) shows thirds lines and a centre cross. These only change the live view, never the photos, and the choice is remembered.
   **Graphs** (on by default) shows two helpers in the right panel. A live **histogram** (RGB like Lightroom, a white luminance line, and how much is blown or black) under the camera settings: it measures the live view picture, which in M mode follows shutter, aperture and ISO (the D750's live view exposure preview was on), so it's a guide, not the raw file's histogram. Its top-right triangle switches Clipping. Under the Focus range map, a **Sharpness** graph plots how sharp the AF box (or the **Whole frame**) is at each focus position you visit, with a bar for the current frame. Sweep the focus through the subject: the curve rises where it is sharp, the sharpest point is marked, and the shaded band where it lifts off its floor is a good **Start** and **End**. It clears itself on Reset, reconnect, autofocus, zoom, a moved focus point, or when the scene changes.
3. **Focus stack:** focus on the nearest part and click **Set here** next to **Start**. Then focus on the farthest part and click **Set here** next to **End**. Choose the **Step** (drive steps between shots) and the number of **Shots** follows, or the other way round. **Pause** waits after each focus move so vibrations settle. **Delay** sets the camera's own exposure delay (Off / 1 / 2 / 3 s, menu d5): the shutter waits that long after it starts to move, so shutter shock dies down before the exposure, and the time estimate includes it. Without an End, the stack runs from Start, or from the current focus, toward far. The hint above the rows says what to do next, each row shows how far that end is from the current focus, and the map below (read-only; it can't be dragged) shows Start, End, every shot and a "now" line for the lens.
   **Preview stack from live view** (above the Start button) checks the range before you shoot. It sweeps the focus from Start to End (at most 24 positions, using the stack's step or a coarser one), takes a live view frame at each position and fuses them into one all-in-focus picture. With 24 frames this takes about 4–5 s, and then the lens goes back to where it was. **Depth map** (or **D**) colours each part by the frame it came from: blue at Start, red at End, grey where nothing came into focus. If a lot of the subject is blue or red, it probably extends past that end of the range. Click the picture, press **Esc** or click **Back to live view** to return. This is a rough preview only: the live view frames are 640×424 JPEGs and aren't aligned, while Zerene works from the full NEFs.
4. **Start focus stack**. **Stop** or **Esc** stops it after the current shot. The lens always approaches Start from the stack's own direction, so the gears' slack is taken up before the first shot. The app checks there is disk space first, and beeps and flashes its taskbar button when the stack ends.

**Last shot (test shots):** after **Take one photo**, the picture switches from live view to the photo you just took. **Live view** / **Last shot** under the picture (or **V**) switch between them, and **Esc** goes back to live view. The shot fills the view (the camera's own full-size JPEG preview, so it appears about 2.7 s after the click, download included). **Click** it to see 100% at that point, **drag** to move around, and click again for the whole picture. **Peaking** and **Clipping** work on the shot too: peaking runs on the full-size picture, and the zebra stripes mark pixels where the **raw** sensor data clipped, not the JPEG (the JPEG blows out earlier). On the left, the histogram shows the shot, with how much of each raw channel clipped, and a **Last shot** box gives the file name and time, shutter, aperture, ISO and white balance (the camera's mode, plus the as-shot colour temperature worked out from the raw file), and the raw highlight headroom, for exposing to the right: *"Brightest raw value 58% of white: about +0.8 EV to spare before clipping"*, or *"Clipped in the raw: G 1.2% · R 0.3% of pixels"*. With *The card only*, the photo is also read into memory for review, without being saved on the PC. After a focus stack, **Last shot** shows its last frame, and **← →** step through the others at the same place and zoom.

**Save to:** *This PC* (the camera keeps nothing on its card), *This PC and the card*, or *The card only*. You choose the folder the first time. Each stack gets its own folder, `<folder>\2026-12-03\Stack001\Stack001_001.NEF …`, which suits Zerene's batch mode. Single photos (**Take one photo**) are saved as `<folder>\<date>\Shot001.NEF`. **Open in Edit** loads the last photos into the Edit tab. If the folder is inside OneDrive, the Save panel warns you, because every NEF would be uploaded.

**Exposure:** shutter speed, aperture and ISO can be changed in the **Camera** panel on the left (in the modes where the camera allows it), so you don't have to touch the camera on the rail. The status line above the picture shows image quality, focus mode and battery. **White balance** can be set there too: pick a mode, or type a colour temperature in **Kelvin** (2500–10000 K) to match your light. That switches the camera to its Kelvin white balance.

**Requirements:** focus is driven by the AF motor, so set the lens and camera focus switches to **AF**, not M. Use the mode dial on P, S, A or M, a shutter speed other than Bulb or Time, and single-frame release.

**"Camera busy" and other problems.** Every camera command runs on one background thread, so the app never sends two at once. When the camera answers *busy* (while it focuses, writes a file or starts live view), the app waits and retries for several seconds instead of failing. If the camera stays busy, the message names any running programs that also talk to it (digiCamControl, NX Studio, Nikon Transfer, Windows Photos import, Lightroom and so on). Close them, or close any Explorer window showing the camera's files, then click **Reconnect**. If the camera is switched off or unplugged, the tab reconnects by itself when it comes back. **Log** opens `%LOCALAPPDATA%\NEF2TIF\camera.log`, which records every camera command with its result and timing, plus connections, busy waits and errors.

Measured with the D750: live view at about 17 frames/s, a focus move of 20–50 steps in about 0.1 s, and a NEF downloaded in about 0.6 s (30 MB/s). A stack shot saved to the PC takes about 1.8 s plus the pause.

## Speed

Measured on a Ryzen 9 5900X (24 threads) with 201 D750 NEFs, writing to an NVMe SSD:

| | NEF2TIF | LibRaw (rawpy, AHD) |
|---|---|---|
| One file | **0.48 s** | 1.24 s |
| Batch, uncompressed | **9–15 files/s** (201 files in 14–22 s) | 3.8 files/s |
| Batch, ZIP | 6.4 files/s | – |
| Decode + process, no disk | 17.9 files/s | – |

Uncompressed output runs at the speed of the drive. Each TIFF is 146 MB, and drive D: sustains about 1.33 GB/s (about 9 TIFFs/s), so a faster SSD gives a faster batch.

### How it is fast

- **Decoding:** LibRaw (C++). Many files decode at the same time on separate threads.
- **Processing in one pass:** black level, white balance, RCD demosaic, color matrix, gamma and rotation, compiled to 8-wide AVX2 code with Numba.
- **Parallel work:** every step releases Python's GIL, so a single image also uses all cores (about 0.05 s per image).
- **TIFF writing:** the pixels go to disk directly from memory. ZIP strips are compressed in parallel with libdeflate.

## Command line

```bat
%LOCALAPPDATA%\NEF2TIF\venv\Scripts\python -m nef2tif --cli "D:\photos" -o "D:\tiff" [-c srgb|adobe|prophoto] [-z]
```

## Tests and benchmark

```bat
%LOCALAPPDATA%\NEF2TIF\venv\Scripts\python -m pytest
%LOCALAPPDATA%\NEF2TIF\venv\Scripts\python bench.py "D:\New folder\raws" "D:\some\scratch\folder"
```

The end-to-end tests use the sample NEFs in `D:\New folder\raws`. Set `NEF2TIF_SAMPLES` to use a different folder.

## Files

| Path | What it is |
|---|---|
| `nef2tif/demosaic.py` | RCD demosaic and color pipeline (Numba) |
| `nef2tif/color.py` | Color matrices, transfer curves, ICC profile builder |
| `nef2tif/tiffio.py` | TIFF writer (uncompressed or ZIP, ICC, EXIF/GPS) |
| `nef2tif/exif.py` | Reads the metadata to carry over from the NEF |
| `nef2tif/convert.py` | Conversion engine (single file and parallel batch) |
| `nef2tif/develop.py` | Editing engine: adjustments, local tone, detail, JPEG export (Numba) |
| `nef2tif/editor.py` | Edit tab (Lightroom-style UI) |
| `nef2tif/wb.py` | Colour temperature / tint maths (as in Adobe's DNG SDK) |
| `nef2tif/photograph.py` | Photograph tab (live view, focus, focus stacking UI) |
| `nef2tif/livegraphs.py` | Photograph tab's live histogram and sharpness-vs-focus graph |
| `nef2tif/shotreview.py` | Photograph tab's Last shot: reads the NEF's preview, raw clipping and headroom, exposure settings |
| `nef2tif/camera.py` | Nikon camera control: PTP operations with busy retries, live view, focus drive, capture/download, stack sequence, camera thread, `camera.log` |
| `nef2tif/wpd.py` | USB transport: raw PTP through Windows Portable Devices (ctypes COM, no extra driver or package) |
| `nef2tif/winexe.py` | Builds `Affinitea.exe` (the Python interpreter with the app's icon and name) and the taskbar identity |
| `nef2tif/gui.py`, `cli.py` | Desktop app and command line |
| `tests/` | 119 tests: synthetic ground truth, LibRaw comparison, TIFF/ICC/EXIF checks, editor engine, camera control against a simulated Nikon |
| `bench.py` | Benchmark, step by step and against LibRaw |
