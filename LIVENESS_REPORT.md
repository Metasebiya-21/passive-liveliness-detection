# Liveness checks: FFT analyzer, MiniFASNet, MN3 and YuNet

*Status as of 27 Nov 2026, from tests run in this project.*

## Bottom line

- **The two checks cover different attacks.**
  - **MiniFASNet** catches flat re-displays of a face: screens, phones, cut-out photos.
  - **The FFT colour-challenge analyzer** catches anything not physically in front of the phone *during this session*: replays, injected video, AI-generated video.
- **MN3 (light-weight-face-anti-spoofing) and MiniFASNet miss different attacks.** On all 150 AxonLabs files MN3 catches 33/36 3D paper masks and half the textile ones, which MiniFASNet misses; MiniFASNet catches the screens, phones and cutouts MN3 lets through. Requiring both to say real catches 83/120 attack files (MiniFASNet alone: 30/120), but keeps MN3's 4/23 rejected genuine faces. See section 3.
- **Neither the colour challenge nor MiniFASNet catches masks.** MiniFASNet missed all 10 mask videos in the sample. The colour challenge hasn't been tested on masks, and probably won't catch them either.
- **YuNet is now the face detector for both** (27 Nov 2026). It fixes MiniFASNet's false "no face" on 28% of real selfies.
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
- **Its original RetinaFace detector missed real faces** (it shrinks each image to about 192 px). Replaced by YuNet with the box reshaped to RetinaFace's proportions (section 4). RetinaFace and the OpenCV < 5 pin it needed are removed; every test passes on OpenCV 4.14 and 5.1.
- **It's still a separate check.** Its verdict isn't combined with the colour challenge's yet.

## 3. MN3 (light-weight-face-anti-spoofing) and combining it with MiniFASNet

**What it does:** [kprokofi/light-weight-face-anti-spoofing](https://github.com/kprokofi/light-weight-face-anti-spoofing)'s MobileNetV3, trained on CelebA-Spoof (2020). One model on the face box widened 1.1×1.05, resized to 128×128; output real / spoof. It runs from its ONNX export with OpenCV DNN, so it needs no torch. Code: branch `review/light-weight-face-anti-spoofing`, `LivenessChecker("lightweight")`.

**How it was tested:** every file of the AxonLabs sample (150: 120 attacks, 25 selfies, 5 genuine "Real" photos), up to 10 frames per video sampled as `check_video` does, both models on the same frames and the same RetinaFace face box. A file is judged real when most of its frames with a face are. `scripts/evaluate_axondata.py` writes the per-frame scores; `scripts/compare_ensembles.py` scores the rules below.

**Attack files caught per type, and genuine files accepted**

| Rule | 3D paper (36) | Cutout (15) | Latex (10) | Screen (5) | Phone (10) | Silicone (11) | Textile (23) | Wrapped paper (10) | **Attacks (120)** | **Genuine (23)** |
|---|---|---|---|---|---|---|---|---|---|---|
| MiniFASNet alone | 0 | 13 | 0 | 5 | 10 | 0 | 2 | 0 | 30 | **23** |
| MN3 alone | 33 | 11 | 0 | 2 | 8 | 4 | 12 | 3 | 73 | 19 |
| MN3, repo's 0.4 spoof cut-off | 34 | 12 | 0 | 3 | 8 | 4 | 13 | 3 | 77 | 17 |
| **AND: real only if both say real** | 33 | **14** | 0 | **5** | **10** | 4 | **14** | 3 | **83** | 19 |
| OR: real if either says real | 0 | 11 | 0 | 2 | 8 | 0 | 1 | 0 | 22 | 23 |
| Mean of the two p_real | 9 | 11 | 0 | 5 | 10 | 0 | 3 | 1 | 39 | 23 |
| Geometric mean of the two p_real | 31 | 12 | 0 | 5 | 10 | 4 | 10 | 3 | 75 | 20 |
| MiniFASNet real AND MN3 p_real > 0.02 | 14 | 13 | 0 | 5 | 10 | 3 | 6 | 3 | 54 | 22 |

7 of the 25 selfies had no face found (RetinaFace, see section 4); they are left out of the genuine count.

**What it shows**
- **The two models are complementary.** MN3 adds the masks, MiniFASNet adds the flat replays. AND keeps the best of each on every attack type.
- **AND costs nothing extra on genuine faces, but inherits MN3's mistakes:** `Selfie_4`, `Selfie_12` and two "Real" photos, three of them with MN3 p_real under 0.05. Loosening MN3's vote only trades caught masks for accepted selfies. No rule here gets both above 90%.
- **Averaging doesn't work:** MiniFASNet gives masks p_real ≈ 1.00, so it outvotes MN3. Only rules that let MN3 veto keep the mask catches.
- **Latex masks beat both** (0/10).

**MN3 with YuNet's face box instead of RetinaFace's** (same frames; here a genuine file with no face found counts as rejected, so out of 30)

| MN3 on | Attacks caught (120) | Genuine accepted (30) | Files with no face found |
|---|---|---|---|
| RetinaFace box | 73 | 19 | 7 |
| YuNet box | **83** | 23 | 0 |
| YuNet box reshaped to RetinaFace proportions | 77 | **26** | 0 |

- **Most of the gain is finding the face:** YuNet finds all 7 selfies RetinaFace misses. MN3 itself still rejects 4 genuine photos on the reshaped box (`Selfie_2`, `Selfie_4`, `Selfie_12`, `Real/1.jpg`), so the box shape fixes only part of its false rejects.
- **The tighter raw YuNet box catches more attacks but rejects more genuine faces**: the same trade as moving a cut-off.
- **YuNet must run on a downscaled frame.** On 4K frames where the face fills the picture it finds nothing (53 of 150 files); with the frame shrunk to 640 px on its longest side it finds a face in all 150. The colour challenge had the same problem in `colour_challenge/regions.py`; it now detects on a frame downscaled the same way (`tests/test_regions.py`).

**Both models on the reshaped YuNet box** (same frames, genuine out of 30)

| Rule | 3D paper | Cutout | Latex | Screen | Phone | Silicone | Textile | Wrapped | **Attacks (120)** | **Genuine (30)** | No face |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniFASNet, RetinaFace box | 0 | 13 | 0 | 5 | 10 | 0 | 2 | 0 | 30 | 23 | 7 |
| MiniFASNet, reshaped YuNet box | 0 | 13 | 0 | 5 | 10 | 0 | 2 | 0 | 30 | **30** | 0 |
| MN3, reshaped YuNet box | 32 | 14 | 0 | 3 | 9 | 4 | 12 | 3 | 77 | 26 | 0 |
| AND, both on RetinaFace box | 33 | 14 | 0 | 5 | 10 | 4 | 14 | 3 | 83 | 19 | 7 |
| **AND, both on reshaped YuNet box** | 32 | 15 | 0 | 5 | 10 | 4 | 13 | 3 | **82** | **26** | 0 |

- **Through the checker itself** (`LivenessChecker("ensemble")` with its YuNet detector, rerun with `scripts/evaluate_axondata.py`): **81/120 attacks, 28/30 genuine** (rejects `Selfie_4` and `Real/1.jpg`), 3 of 1,230 frames without a face. It differs from the row above by one attack and two selfies because the experiment rounded YuNet's box to whole pixels before reshaping it: a 1 px shift is enough to flip MN3 on borderline faces.
- **This is the best combination so far:** the same attacks as AND on RetinaFace (82 vs 83), with 7 more genuine faces accepted, because none goes undetected.
- **MiniFASNet loses nothing on YuNet's box**: identical attack results, and every genuine face accepted.
- **The 4 remaining genuine rejects are all MN3's** (`Selfie_2`, `Selfie_4`, `Selfie_12`, `Real/1.jpg`).
- **MN3 is sensitive to where the box sits.** On the spoof sample `images/sample/image_F2.jpg` its p_real swings from 0.32 to 0.99 when the box moves about 10 px; on the YuNet box it calls that spoof real. The ensemble still rejects it through MiniFASNet.

**Limits**
- **The genuine side is tiny and all still images:** 23 photos, no genuine video, while attacks are mostly videos. Part of MN3's gap may be image vs. video, not attack vs. real. Genuine phone videos are needed before choosing a rule.
- **Not the repo's face detector:** MN3 was paired with OpenVINO's face detector in its demo; here it gets RetinaFace's or YuNet's box.
- **The rules were compared on the data they are reported on.** Fine for comparing rules; any tuned cut-off needs a separate test set.
- MiniFASNet's verdict here is p_real > 0.5; the service takes the most likely of its 3 classes, which can differ on borderline frames.

## 4. YuNet (face detector)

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

| Attack | MiniFASNet | MN3 | FFT colour challenge |
|---|---|---|---|
| Screen and phone replay | ✅ tested | ⚠️ 10/15 | ✅ expected (not physically present) |
| Printed or cut-out photo | ✅ tested | ⚠️ 11/15 | ✅ tested (synthetic photo) |
| Injected or pre-recorded video | ❌ | ❌ | ✅ tested (GenAI video) |
| AI-generated video | ❌ tested | untested | ✅ tested |
| Masks (paper, latex, silicone, textile) | ❌ tested 2/90 | ⚠️ 52/90: 3D paper 33/36, textile 12/23, latex 0/10 | ⚠️ likely passes (untested) |
| Real-time deepfake reacting to the colours | ❌ | ❌ | ⚠️ not ruled out |

## Recommendations

1. **Calibrate the FFT thresholds** the thresholds on real phone captures (real users and replays).
2. **Fuse the two checks.** A colour-challenge failure must veto a high MiniFASNet score, as the GenAI video showed.
3. ~~Switch MiniFASNet to the reshaped YuNet box~~ **Done** (27 Nov 2026), for every backend. RetinaFace and the OpenCV < 5 pin are removed (tests pass on OpenCV 4.14 and 5.1). Still to do: confirm on real-user captures.
4. **Close the mask gap** with a model trained on mask attacks. Short term, MN3 with a veto (section 3) catches most 3D paper masks and about half the textile ones, but it must first be checked on genuine phone videos. AxonLabs' data covers masks, but its CC BY-NC licence rules out commercial use; a commercial licence or other data is needed.
5. ~~Check the RetinaFace weights' licence~~ No longer needed: the code doesn't use RetinaFace any more.

**Evidence caveat:** apart from section 3 (all 150 files), most attack results come from 2 videos per attack type. They show patterns, not rates. A miss is solid evidence; a single success could be luck.
