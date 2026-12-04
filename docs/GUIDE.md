# FaceSwap Live: user guide

FaceSwap Live replaces your face in the MacBook camera with a face from a photo, in real time,
and can change your voice. The result goes to a preview window, to calls (FaceTime, Zoom,
Google Meet, Discord, WhatsApp Web…) through a virtual camera and a virtual microphone, and to
mp4 recordings.

> **Use only your own face and voice, or those of people who agreed.** Never pose as a real
> person, especially a public figure, and tell the people you talk to that the face or voice is
> changed. The swap models are for non-commercial use only.

Contents: [First start](#1-first-start) · [The window](#2-the-window) ·
[Face swap](#3-face-swap) · [Video calls](#4-video-calls-virtual-camera) ·
[Voice changer](#5-voice-changer) · [AI voices](#6-ai-voices) · [Recording](#7-recording) ·
[Recipes](#8-recipes) · [Shortcuts and menus](#9-shortcuts-and-menus) ·
[Files](#10-where-files-are) · [Problems](#11-problems)

---

## 1. First start
1. Install: open the `.dmg` and drag **FaceSwap Live** to Applications, or run from source with
   `uv run python -m faceswap` (see the [README](../README.md)). The app is not notarized, so the
   first open needs **System Settings → Privacy & Security → Open Anyway** once.
2. **Models.** The app lists the models it needs, with size, source and license; ★ marks the
   recommended set. Nothing is downloaded until you click **Download**. More models later:
   **Help → Download Models…**.
3. **Permissions.** Allow the **camera**, and the **microphone** (recordings, voice changer).
4. **Speed check.** On the first start (camera off) the app times the face swap on your Mac for a
   few seconds; after that every Mode and Enhance option shows the expected speed, e.g.
   `~17 fps on this Mac`. Amber with ⚠ = slow (under 10 fps) or not enough memory.

## 2. The window
| Area | What is there |
|---|---|
| Top row | **Camera** picker and **Start** / Stop |
| Preview | The live result (and the overlay with FPS / delay when **Overlay** is on) |
| Faces | **Add faces…**, the gallery of photos (click one or press **1-9**), **Remove** |
| Face options | Mode, Model, Mask, Hands in front, Match color, Keep my mouth, Enhance |
| Voice row | **Change voice**, Effect, Pitch, Timbre / Similarity, Test, Call in, Sync lips, level meter |
| Output | **Virtual camera**, **● Record**, **Recordings** |

Settings are saved automatically and restored on the next start.

## 3. Face swap
### Faces
- **Add faces…**: one or more photos, each with one clear, frontal, well-lit face. A sharp photo
  matters more than its size.
- **Combine** (on by default): add 3-5 photos of the same person with different angles and
  light; the app combines them into one, more accurate face (the label shows "+ N more of this
  person"). Untick it to use each photo on its own.
- Switch faces by clicking a thumbnail or pressing **1-9**.
- **0** toggles **Original / Swapped**: your real face or the selected one, instantly.

### Options
| Option | What it does | When to use |
|---|---|---|
| **Mode: Low latency** | ~17 fps, ~90 ms delay | Calls: lips match your voice |
| **Mode: Smooth** | ~21-28 fps, ~175-270 ms delay | Recordings, a smoother picture |
| **Mode: Light** | Low latency capped at a steady 15 fps | MacBook Air / base chips, a cooler Mac |
| **Model** | HyperSwap 1a (default), 1b, 1c, inswapper | 1a is sharpest; compare 1b/1c live, they differ in look |
| **Mask: Oval** | The face inside a soft oval | Safest, works for everyone |
| **Mask: Face outline** | Follows your jaw line | Wider faces, beards |
| **Mask: Face shape (AI)** | Finds skin, eyes, nose, lips pixel by pixel | Hair over the forehead, ears; −1-3 fps |
| **Hands in front** | Hands, a cup or a microphone in front of the face stay visible | When you gesture near the face |
| **Match color** | The new face takes your camera's brightness and white balance | Almost always: no seam at the neck; free |
| **Keep my eyes** | Shows your real eyes (lids, lashes): your own gaze and blinks | When the photo's eyes look "stuck"; best with similar eye shapes |
| **Keep my mouth** | Shows your real mouth. **Size** = how much around the lips, **Edge** = softness | Natural speech and teeth |
| **Sharpen** | Brings back fine detail (eyes, lashes, teeth, skin) the swap model softens; free | 20-40 % for calls; too high looks crisp / noisy |
| **Enhance** (GPEN / GFPGAN) | Re-renders the face sharper. **Strength** = how much is blended in | Recordings; GPEN ≈ −40 % fps, GFPGAN ≈ −70 % |
| **Overlay**, **Show faces** | FPS, delay and face boxes in the preview only | Checking speed; never sent to calls |

Tips: even, frontal light helps most. If the swap flickers or stops ("No face in view"), face
the camera and add light.

## 4. Video calls (virtual camera)
**Once per Mac** (the app offers to install OBS if it is missing):
1. Install **OBS Studio**, open it, click **Start Virtual Camera**.
2. Allow it in **System Settings → General → Login Items & Extensions → Camera Extensions**,
   restart the Mac, then **Stop Virtual Camera** and quit OBS. OBS does not need to run later.

**Every call:**
1. In FaceSwap Live tick **Virtual camera** and press **Start**.
2. In the call app choose the camera **OBS Virtual Camera** (FaceTime: menu bar → **Video**).
3. Use **Mode: Low latency** so lips match your voice.

**WhatsApp:** the Mac app shows a black picture with virtual cameras; call from
**web.whatsapp.com in Chrome** and pick OBS Virtual Camera there.

The virtual camera always sends 30 fps and never includes the overlay. Help → **Voice and Camera
for Calls…** shows these steps inside the app.

## 5. Voice changer
**Once per Mac:** the free virtual microphone **BlackHole 2ch** is needed. The app offers to
install it when you tick **Change voice** (macOS asks for your password; restart the Mac after).

**Every call:**
1. Tick **Change voice** (works without the camera).
2. Choose the **Effect**:
   - **Pitch / Timbre**: instant (~45 ms). **Pitch** = higher / lower voice, **Timbre** = the
     voice's "size" (move both to sound like another person).
   - **AI: <voice>**: another voice, see [AI voices](#6-ai-voices).
3. **Test** records a few seconds from your microphone and plays them changed: exactly what the
   call hears.
4. **Call in:** keep **Safari / FaceTime**; switch to **Chrome, Zoom, Discord** only if the other
   side hears nothing from those apps.
5. In the call app choose the microphone **BlackHole 2ch**.
6. Safari / FaceTime: **Control Center → Mic Mode → Standard** (Voice Isolation does not work with
   a virtual microphone; once per app).

The level meter shows that your microphone is heard. Recordings take the changed voice while
Change voice is on.

## 6. AI voices
An AI voice (RVC v2) turns your speech into another voice, keeping your words and intonation.

**First use:** the app asks to download two shared models (ContentVec 378 MB, RMVPE 362 MB).
The first start on a Mac prepares the GPU model for 1-2 minutes (only once; later ~1 s). Until
the voice is ready, the call gets **silence**, never your real voice; the voice row shows the
progress.

### Getting voices
- **Get a free voice (Tsukuyomi-chan)…**: an official free character voice. Its author's credit
  is shown while it is used; no politics or attacks on real people (author's terms).
- **Add voice…**: an RVC **v2** voice file `.pth` (or a `.zip` with it), plus its `.index` if
  there is one. You must confirm it is your own voice, a fictional / synthetic voice you may use,
  or that its owner agreed. The app converts it in ~10 s. RVC v1 voices are not supported.
- **Your own voice**: train an RVC v2 model on a few minutes of clean recordings of yourself
  (or of someone who agreed), then add it with Add voice.

### Settings
| Setting | What it does |
|---|---|
| **Pitch** | Moves your voice into the voice's range in semitones. Male → female voice ≈ +12, female → male ≈ −12. |
| **Similarity** | Only for voices with an `.index`. How much your accent and manner are replaced by the original speaker's. 0 % = clearest words, your manner; 50 % = default; 75 %+ = closer to the original but words can blur. Start at 50 and use Test. |
| **Sync lips** | The AI voice reaches the call ~0.5 s after you speak; Sync lips holds the virtual camera back by the same time so lips match. On by default. |

**"AI voice can't keep up"** (amber, in the voice row) means the Mac is too busy to make the
voice in real time, so the call hears gaps. Turn off **Hands in front** or **Enhance**, use Mode
**Light**, and close heavy apps (other video apps, screen recording).

## 7. Recording
- **● Record** or **R** records the output with sound into
  `~/Movies/FaceSwap Live/faceswap_<date>_<time>.mp4` (H.264 + AAC).
- **Recordings** shows the folder, opens it in Finder or changes it.
- Picture and sound are aligned by capture time, so lips are in sync in the file in any mode:
  **Smooth** and **Enhance** are good choices for recordings.

## 8. Recipes
**Video call with another face and voice**
1. Add the face photo, select it. Mode **Low latency**, Mask **Oval**, **Match color** on.
2. Tick **Virtual camera**, press **Start**.
3. Tick **Change voice**, pick the Effect (Pitch / Timbre or an AI voice), press **Test**.
4. AI voice: keep **Sync lips** on.
5. In the call app: camera **OBS Virtual Camera**, microphone **BlackHole 2ch**.

**Best-looking recording:** Mode **Smooth**, Enhance **GPEN** (Strength ~30-50 %),
**Keep my mouth** on, then **● Record**.

**Older or base Mac:** Mode **Light**, Enhance **Off**, Mask **Oval**, Hands in front off.

## 9. Shortcuts and menus
| Key | Action |
|---|---|
| **1-9** | Switch to face 1-9 of the gallery |
| **0** | Original ↔ Swapped |
| **R** | Start / stop recording (while the camera runs) |
| **Delete** | Remove the selected face |

Click the video first if a text field has focus.

- **View → Appearance**: Dark (default), Light or Match System.
- **Help → Keyboard Shortcuts and Tips**, **Voice and Camera for Calls…**,
  **Download Models…**, **Show Models Folder**, **Show Log Folder**.

## 10. Where files are
| What | Where |
|---|---|
| Settings | `~/Library/Application Support/FaceSwapLive/config.json` |
| Models and AI voices (app) | `~/Library/Application Support/FaceSwapLive/models` (voices in `models/voices/`) |
| Models (from source) | `models/` in the project folder |
| Recordings | `~/Movies/FaceSwap Live/` (changeable) |
| Log | `~/Library/Logs/FaceSwap Live/faceswap.log` (Help → Show Log Folder) |
| Compiled GPU models (cache) | `~/Library/Caches/FaceSwap Live` (kept under ~10 GB, unused parts removed automatically; safe to delete, rebuilt when needed) |

To remove an AI voice, delete its folder in `models/voices/` while the app is closed.

## 11. Problems
| Problem | Fix |
|---|---|
| Black preview, camera does not open | System Settings → Privacy & Security → **Camera** → enable the app (or Terminal / PyCharm when running from source), restart it |
| No sound in recordings | Same place → **Microphone** |
| Call app has no OBS Virtual Camera | Do the OBS steps in [Video calls](#4-video-calls-virtual-camera), restart the Mac, then the call app |
| The other side hears nothing | Microphone **BlackHole 2ch** in the call app; try **Call in: Chrome, Zoom, Discord**; Mic Mode **Standard** |
| The voice is choppy in calls | See "AI voice can't keep up" in [AI voices](#6-ai-voices) |
| AI voice words are slurred | Lower **Similarity** (30-50 %) |
| "No face in view" | Face the camera, even light |
| Low FPS | Enhance **Off**, Mode **Light** or **Smooth**, close GPU-heavy apps |

More: the [README](../README.md) troubleshooting table. If something crashes, send the log
(Help → Show Log Folder).
