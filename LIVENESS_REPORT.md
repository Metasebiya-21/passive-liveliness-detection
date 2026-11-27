# Liveness checks: FFT analyzer, MiniFASNet and YuNet

*Status as of 25 Nov 2026, from tests run in this project.*

## Bottom line

- **The two checks cover different attacks.**
  - **MiniFASNet** catches flat re-displays of a face: screens, phones, cut-out photos.
  - **The FFT colour-challenge analyzer** catches anything not physically in front of the phone *during this session*: replays, injected video, AI-generated video.
- **Neither catches masks.** MiniFASNet missed all 10 mask videos in the sample. The colour challenge hasn't been tested on masks, and probably won't catch them either.
- **YuNet should become the face detector for both.** It fixes MiniFASNet's false "no face" on 28% of real selfies.
- **The FFT analyzer is implemented** (26 Nov 2026). The results below were produced with the same code, before it was moved into the repo.

---

## 1. FFT colour-challenge analyzer

**What it does:** the phone screen flashes a random colour sequence, secret and revealed just in time, while it records the face. The analyzer checks that the face's colour followed that exact sequence:
1. **Colour, not brightness:** it tracks the face's colour mix (chromaticity), so lighting changes don't count.
2. **Delay and strength:** it finds the face's reaction delay (0–300 ms) and how closely the colour follows, using FFT cross-correlation.
3. **Change by change:** it checks that most individual colour changes were followed.
4. **Face vs. background:** the face, being close to the screen, must react more strongly than the background.

The result is pass / fail / inconclusive, which becomes `live` / `spoof` / `retry`.

**Status:** the pipeline is complete and tested end to end. Session API, Redis, tusd uploads, the worker and the audit store pass all tests, including a Docker Compose integration test. The signal functions in `src/liveness_service/ml/colour_challenge/signals.py` pass their 13 tests in `tests/test_colour_signals.py`.

**Results**

| Test | Outcome | Key numbers |
|---|---|---|
| Synthetic real face, 30–250 ms lag, 10 noise seeds | ✅ pass 40/40 | correlation 0.90 (threshold 0.5) |
| Another session's colour sequence | ✅ fail | correlation 0.20 |
| Flat photo (face reacts like its background) | ✅ fail | face/background ratio 0.84 (min 1.5) |
| Very weak response (e.g. bright sunlight) | ✅ inconclusive → retry | |
| **GenAI video** (46 s, AI-generated person) | ✅ **spoof, 6/6 random sessions** | correlation 0.12, step match 56% |

**Limits**
- **Masks:** a person wearing one in front of the phone reflects the screen's light, so it would likely pass. Untested.
- **Real-time deepfakes:** an attacker who reads each colour live and tints the generated face within the delay window is not ruled out.
- **Thresholds:** they are tuned on synthetic data only; they need calibrating on real phone captures.

## 2. MiniFASNet (passive single-image model)

**What it does:** classifies one face crop as real or one of two attack types. Two models (crops at 2.7× and 4× the face box) are averaged. They were trained in 2020 by Minivision on print and replay attacks, with a Fourier-spectrum helper branch used only during training.

**Results**

| Input | Caught / accepted |
|---|---|
| Screen and phone replays (4 videos) | ✅ 4/4 caught |
| Cutout photo attacks (2) | ✅ 2/2 caught |
| **Masks** (3D paper, wrapped paper, latex, silicone, textile: 10 videos) | ❌ **0/10 caught**, mostly judged 90–100% real |
| **GenAI video** | ❌ judged real, 30/30 frames, confidence 1.00 |
| Real selfies (25) | accepted 18/18 where a face was found, but **7/25 had no face detected** |

The attack and selfie rows come from the AxonLabs Kaggle sample (CC BY-NC 4.0), at 2 files per attack type.

**Limits**
- **It only knows flat replays.** It has never seen masks or synthetic faces.
- **Its RetinaFace detector misses real faces.** It shrinks each image to about 192 px before looking.
- **It depends on an old OpenCV feature.** RetinaFace needs OpenCV's Caffe loader, which forces OpenCV below version 5.
- **It's still a separate check.** Its verdict isn't combined with the colour challenge's yet.

## 3. YuNet (face detector)

**What it does:** a small (0.2 MB, MIT-licensed) OpenCV face detector that also returns 5 landmarks. It already locates the skin regions (forehead and cheeks) and the background ring for the FFT analyzer.

**Tested as MiniFASNet's detector instead of RetinaFace**

| | RetinaFace | YuNet, box reshaped to RetinaFace proportions |
|---|---|---|
| Real selfies with no face found | 7/25 | **0/25** |
| Real selfies accepted | 18/25 | **25/25** |
| Flat attacks caught | 6/6 | 5/6 (the miss was a borderline file: 40% → 60% of frames judged real) |
| Masks, GenAI | 0/11 | 0/11 (no change) |

YuNet's raw boxes are narrower (×0.87) and taller (×1.18) than RetinaFace's. Without reshaping, it flipped one cutout attack and one selfie, because MiniFASNet was trained on RetinaFace-shaped crops.

## Coverage by attack type

| Attack | MiniFASNet | FFT colour challenge |
|---|---|---|
| Screen and phone replay | ✅ tested | ✅ expected (not physically present) |
| Printed or cut-out photo | ✅ tested | ✅ tested (synthetic photo) |
| Injected or pre-recorded video | ❌ | ✅ tested (GenAI video) |
| AI-generated video | ❌ tested | ✅ tested |
| Masks (paper, latex, silicone, textile) | ❌ tested 0/10 | ⚠️ likely passes (untested) |
| Real-time deepfake reacting to the colours | ❌ | ⚠️ not ruled out |

## Recommendations

1. **Calibrate the FFT thresholds** the thresholds on real phone captures (real users and replays).
2. **Fuse the two checks.** A colour-challenge failure must veto a high MiniFASNet score, as the GenAI video showed.
3. **Switch MiniFASNet to the reshaped YuNet box**, after confirming on a larger set of real-user captures. That removes RetinaFace and the OpenCV < 5 pin.
4. **Close the mask gap** with a model trained on mask attacks. AxonLabs' data covers masks, but its CC BY-NC licence rules out commercial use; a commercial licence or other data is needed.
5. **Check the RetinaFace weights' licence** if they stay in use: some InsightFace models are non-commercial.

**Evidence caveat:** most attack results come from 2 videos per attack type. They show patterns, not rates. A miss is solid evidence; a single success could be luck.
