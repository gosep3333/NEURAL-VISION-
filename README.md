# Neuronal Vision 2.0

Live, on-device object detection and identification for iPhone (Safari). Everything runs on the phone. Nothing is uploaded. It works offline after the first load.

## Put it online (free, iPhone only, about 5 minutes)

Safari only allows the camera on an https:// address, so the files need to be hosted once. Opening index.html from the Files app will not work.

**GitHub Pages**

1. In the Files app, tap the zip. It unzips into a folder.
2. In Safari, go to github.com and sign in (or create a free account).
3. Tap **+** → **New repository**. Name it `neuronal-vision`, set it to **Public**, and tap **Create repository**.
4. Tap **uploading an existing file**, then **choose your files**. Open the unzipped folder, tap **Select**, select all the files, and tap **Open**. Tap **Commit changes**.
5. Go to the repository's **Settings** → **Pages**. Under **Branch**, pick **main** and **/(root)**, then tap **Save**.
6. Wait about a minute. Your app is at `https://YOUR-USERNAME.github.io/neuronal-vision/`.

**Netlify Drop** also works: open app.netlify.com/drop and upload the folder.

## Install it on your Home Screen

1. Open your link in Safari.
2. Tap **Share** → **Add to Home Screen**. Keep **Open as Web App** on, then tap **Add**.
3. Open it from the new icon and tap **Start camera**. Allow camera access.
4. Open **Settings** → **Download everything for offline**. Wait until every item says **Stored**.
5. Test it: turn on Airplane Mode and open the app from the icon.

## What it does

- **Detect**: live boxes at camera speed with tracking and smoothing, so labels do not flicker.
- **Identifier**: 3,100+ labels (everyday objects, tech, food, plants, animals, dog and cat breeds). It only compares labels that fit what the detector found, and keeps the broad name ("mouse") when it is not sure of the exact one ("Apple Magic Mouse"). Adjust **Strictness** in Settings.
- **Tap anything** to identify it, with the top 3 guesses. **What is this?** writes a one-sentence description. **Teach as my thing** makes it recognize *your* keys, dog, or mug.
- **Find**: type any words (keys, red mug) and it looks for them.
- **People**: skeleton tracking, a people counter and optional face recognition for people who agreed (Settings → People I know).
- **Dot projector**: glowing dots on body joints, hands, face mesh and objects, plus a depth dot field.
- **Distance**: approximate distance to objects (~).
- **Far mode** and **zoom** (slider or pinch): for small and distant objects.
- **Snap**: freezes the frame and analyses it at maximum accuracy with tiling.
- **Memory**: when and where things were last seen.
- **Compare models**: speed tests on your phone, and **Find best fit** picks the most accurate detector that stays smooth.
- **Accuracy test**: upload photos named after their contents (cup-1.jpg) and get a score.

## Models (downloaded once, then stored on the phone)

| Feature | Model | Source |
|---|---|---|
| Detector | EfficientDet-Lite0 / Lite2 (MediaPipe) | storage.googleapis.com |
| People / hands / face mesh | MediaPipe Pose, Hand, Face landmarkers | storage.googleapis.com |
| Identifier | CLIP ViT-B/32 or B/16 | huggingface.co (Xenova) |
| Find | OWL-ViT base | huggingface.co (Xenova) |
| Depth | Depth Anything (small) | huggingface.co |
| What is this? | Florence-2 base | huggingface.co (onnx-community) |
| Face recognition | face-api (tiny detector + recognition net) | cdn.jsdelivr.net |

Libraries: MediaPipe Tasks Vision 1.2.3, Transformers.js 4.3.2, face-api 1.7.15 (all from cdn.jsdelivr.net, pinned).
If a model ever fails to load, you can swap its source in **Settings** → **Advanced**.

## Files

`index.html` (layout), `app.js` (camera, tracking, rules, interface), `ai.js` (identifier, find, depth, describe), `mp.js` (MediaPipe and face models), `labels.js` (label list), `store.js` (on-device storage), `sw.js` (offline), `manifest.json` and icons (Home Screen app).
