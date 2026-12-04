# GEMINI.md - TinyML HAR Context & Knowledge Base

> **Project Name:** Elder-Care Real-Time Human Activity Recognition (HAR) on TinyML Edge  
> **Repository:** `D:\Github\TinyML-HAR`  
> **Primary Target:** Ultra-low latency, low-power, zero-dependency on-device mobile/wearable activity inference.  
> **Last Updated:** 2026-09-17  

---

## 1. Executive Summary & Objective

This repository contains an end-to-end TinyML pipeline for real-time Human Activity Recognition (HAR) designed primarily for elder-care and safety monitoring (fall risk, sedentary behavior, mobility transitions, and inactive phone surfaces).

The core challenge addressed is **deploying robust neural models directly onto resource-constrained edge hardware (Android smartphones, wearable microcontrollers)** under strict operational bounds:
- **Storage/Flash Footprint:** < 300 KB (achieved ~37 KB with INT8 quantization).
- **Inference Latency:** < 10 ms (achieved < 1 ms on 64-bit ARM).
- **RAM Footprint:** < 5 MB app overhead.
- **Zero Flex Delegate Dependency:** 100% native TFLite micro-kernels (`TFLITE_BUILTINS_INT8`), completely avoiding the bulky `SELECT_TF_OPS` library (~40-50 MB overhead).
- **Rotational Invariance:** Full 3D rotation data augmentation to handle arbitrary device pocket/hand orientations.
- **Zero Data Leakage:** Leave-One-Subject-Out (LOSO) cross-subject evaluation across 51 unique participants.

---

## 2. Architectural Comparison & Benchmark Results

Three distinct architectural paradigms were developed, trained, quantized, and benchmarked:

| Architecture | Paradigm | Params / Size (.tflite) | Quantization | Val Acc | Macro F1 | TFLite Delegate | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Model 1: DS-CNN + GRU** | Hybrid Spatio-Temporal | ~35 KB | Dynamic / FP32 fallback | 92.43% | 0.89 | Requires **Flex Delegate** (`SELECT_TF_OPS`) | Deprecated for edge micro |
| **Model 2: DeepConvLSTM** | Stacked Conv + 2-layer LSTM | ~220 KB | Dynamic / FP32 fallback | 95.62% | 0.93 | Requires **Flex Delegate** (`SELECT_TF_OPS`) | Academic baseline |
| **Model 3: Pure Pool-Free 1D-CNN** | Strided 1D-CNN + GAP | **37.20 KB** | **Full INT8 (`TFLITE_BUILTINS_INT8`)** | **95.72%** | **0.95** | **100% Native Micro-Kernels** | 🏆 **Production Champion** |

### Why Model 3 (Pure Pool-Free 1D-CNN) is the Champion:
1. **No Recurrent Loops:** Eliminates LSTMs and GRUs, allowing direct full INT8 hardware acceleration without runtime graph partitioning or dynamic tensor list allocations.
2. **Strided Convolutions over Pooling:** Uses `strides=2` instead of `MaxPooling1D` to downsample spatial activations without caching intermediate pooling maps.
3. **Global Average Pooling (GAP):** Eliminates massive dense flatten layers, slashing parameter count and preventing overfitting.
4. **LOSO Generalization:** Achieved **80.97% ± 12.92%** across 51 unseen subjects in leave-one-subject-out testing.

---

## 3. Dataset & Kinematic Feature Pipeline

### 3.1 Dataset Specifications
- **Primary Dataset:** **WISDM v2.0 Dataset** (`data/WISDM Dataset/`)
  - Sensors: Tri-axial Accelerometer (`accel/data_*_accel_phone.txt`) & Gyroscope (`gyro/data_*_gyro_phone.txt`).
  - Subjects: 51 participants (IDs 1600–1650).
  - Raw Sampling Rate: ~20 Hz ($f_s = 20\text{ Hz}$).
  - Alignment: Nearest-neighbor timestamp merge (`pd.merge_asof` with 25 ms tolerance).
- **Secondary/Historical Datasets:** UCI HAR Dataset (`data/UCI HAR Dataset/`), MobiAct (`data/MobiAct/`).

### 3.2 Windowing & Kinematics
- **Window Length:** 2.5 seconds = **50 timesteps** ($50 \times 1/20\text{s}$).
- **Sliding Overlap:** 50% overlap = **25 timesteps step size**.
- **Input Tensor Shape:** `(Batch, 50, 11)` (50 timesteps, 11 kinematic channels).

### 3.3 The 11 Kinematic Channels
To ensure rotational robustness and distinct separation of dynamic movements from static postures:
1. `x_acc`: Raw phone acceleration along X-axis ($m/s^2$).
2. `y_acc`: Raw phone acceleration along Y-axis ($m/s^2$).
3. `z_acc`: Raw phone acceleration along Z-axis ($m/s^2$).
4. `acc_mag`: Signal Magnitude Vector ($SMV_{acc} = \sqrt{x_a^2 + y_a^2 + z_a^2}$).
5. `body_acc_mag`: Dynamic body acceleration magnitude ($4^{\text{th}}$-order Butterworth high-pass filtered, cutoff 0.5 Hz).
6. `tilt_angle`: Pitch/tilt angle derived from $\arccos(\frac{\mathbf{a}_{\text{raw}} \cdot \mathbf{g}}{\|\mathbf{a}\| \|\mathbf{g}\|})$ via Butterworth low-pass gravity extraction (cutoff 0.5 Hz).
7. `x_gyro`: Raw phone angular velocity along X-axis ($rad/s$).
8. `y_gyro`: Raw phone angular velocity along Y-axis ($rad/s$).
9. `z_gyro`: Raw phone angular velocity along Z-axis ($rad/s$).
10. `gyro_mag`: Total rotational velocity magnitude ($SMV_{gyro} = \sqrt{x_g^2 + y_g^2 + z_g^2}$).
11. `gyro_body_mag`: High-pass filtered dynamic rotational magnitude (cutoff 0.5 Hz).

### 3.4 Target Classes (7-Class Scheme)
- **Class 0:** Walking (WISDM Code `A`)
- **Class 1:** Jogging (WISDM Code `B`)
- **Class 2:** Stairs (WISDM Code `C` - Upstairs & Downstairs)
- **Class 3:** Sitting (WISDM Code `D`)
- **Class 4:** Standing (WISDM Code `E`)
- **Class 5:** Postural Transitions (Dynamic intermediary state detected when dominant class < 85% of window)
- **Class 6:** Not-On-Body Anomaly (Static phone surfaces / synthetic 1.0g gravity vector with minimal sensor jitter; crucial for identifying abandoned devices or false-positive fall scenarios)

### 3.5 Robustness & Augmentations
- **SO(3) Random 3D Rotation Matrix Augmentation:** Applies random $R_z \cdot R_y \cdot R_x$ rotations across spatial vectors during training to prevent pocket-orientation bias.
- **Synthetic Not-On-Body Generator:** Generates unit gravity vectors with Gaussian micro-jitter ($N(0, 0.02)$ for acc, $N(0, 0.005)$ for gyro).

---

## 4. Repository Structure & Key Components

```
D:\Github\TinyML-HAR\
├── GEMINI.md                                    # This persistent context file
├── README.md                                    # Root README
├── requirements.txt                             # Python dependencies (numpy, pandas, tensorflow, etc.)
├── .gitignore                                   # Ignore rules for raw data, models, checkpoints
│
├── X_all_windows.npy                            # Precompiled 50x11 windows for all 51 subjects
├── y_all_labels.npy                             # Precompiled labels for all 51 subjects
├── subject_ids.npy                              # Participant IDs corresponding to each window
│
├── data/                                        # Raw and uncompressed datasets (gitignored)
│   ├── WISDM Dataset/                           # WISDM v2.0 raw txt streams (accel/ and gyro/)
│   ├── UCI HAR Dataset/                         # UCI HAR benchmark data
│   └── MobiAct/                                 # MobiAct fall/activity data
│
├── notebooks/
│   ├── Model.ipynb                              # Exploratory experiments notebook
│   ├── lstm.py                                  # Legacy UCI HAR DeepConvLSTM implementation
│   │
│   └── WISDM Dataset Models/                    # Production Scripts & Pipelines
│       ├── preprocess_har.py                    # Multi-core raw data ingest, 11-ch features, augmentations
│       ├── compile_loso.py                      # Multi-subject synchronized window compiler (51 subjects)
│       ├── check_leakage.py                     # Data leakage and window overlap verification utility
│       ├── Pure_CNN.py                          # Training script for Model 3 (Pure Pool-Free 1D-CNN)
│       ├── cnn_model.py                         # Training script for Model 1 (DS-CNN + GRU)
│       ├── DeepConvLSTM.py                      # Training script for Model 2 (DeepConvLSTM)
│       ├── quantize_pure_cnn.py                 # Full INT8 quantization script with representative dataset
│       ├── quantize_cnn.py                      # Dynamic quantization for Model 1
│       ├── quantize_lstm.py                     # Dynamic quantization for Model 2
│       ├── evaluate.py                          # Master quantized edge inference evaluation suite
│       ├── evaluate_cnn.py                      # Detailed evaluation with confusion matrix & rotation stress
│       ├── benchmark.py                         # TFLite binary structural comparison & op inspector
│       ├── run_loso_eval.py                     # Leave-One-Subject-Out (LOSO) cross-validation sweep
│       ├── profile_on_phone.py                  # ADB automation for on-device benchmark profiling
│       ├── best_pure_cnn_model.keras            # Trained Keras checkpoint (Pure CNN)
│       ├── pure_cnn_quantized.tflite            # Exported Full INT8 binary (37.2 KB)
│       ├── best_har_windows_model.keras         # Trained Keras checkpoint (DS-CNN GRU)
│       ├── har_model_quantized.tflite           # Exported DS-CNN GRU binary
│       ├── best_deepconvlstm_model.keras        # Trained Keras checkpoint (DeepConvLSTM)
│       └── deepconvlstm_quantized.tflite        # Exported DeepConvLSTM binary
│
└── TinyMLBenchmark/                             # Android Studio Physical Profiling Application
    ├── build.gradle.kts                         # Root gradle config
    ├── gradle/                                  # Gradle wrapper
    └── app/
        ├── build.gradle.kts                     # App dependencies (TFLite 2.17.0, flex-ops 2.16.1, arm64-v8a)
        └── src/main/
            ├── AndroidManifest.xml
            ├── assets/                          # Deployed TFLite models for phone testing
            │   ├── m1_ds_cnn_gru.tflite
            │   ├── m2_deepconvlstm.tflite
            │   └── m3_poolfree_1dcnn.tflite
            └── java/com/example/tinymlbenchmark/
                ├── MainActivity.kt              # Multi-model timed benchmark UI runner
                └── BenchmarkEngine.kt           # On-device profiler: Latency, RAM (PSS), CPU, Battery
```

---

## 5. Development Workflows & How-To Guide

### 5.1 Environment Setup
```powershell
# In PowerShell:
cd D:\Github\TinyML-HAR
pip install -r requirements.txt
```

### 5.2 Preprocessing & Feature Compilation
To regenerate the synchronized 11-channel matrices:
```powershell
cd "D:\Github\TinyML-HAR\notebooks\WISDM Dataset Models"
python preprocess_har.py     # Generates X_train_processed.npy, X_test_processed.npy
# OR for full 51-subject LOSO compile:
python compile_loso.py        # Generates X_all_windows.npy, y_all_labels.npy, subject_ids.npy
```

### 5.3 Training the Champion Model (Model 3)
```powershell
python Pure_CNN.py
```
- Trains for 30 epochs with EarlyStopping (`patience=6`) and ReduceLROnPlateau (`factor=0.5, patience=2`).
- Saves weights to `best_pure_cnn_model.keras`.

### 5.4 INT8 Quantization (Native Micro-Kernels)
```powershell
python quantize_pure_cnn.py
```
- Ingests `best_pure_cnn_model.keras`.
- Feeds 100 representative samples from `X_train_processed.npy`.
- Forces `TFLITE_BUILTINS_INT8` with `tf.int8` input and output types.
- Generates `pure_cnn_quantized.tflite` (~37 KB).

### 5.5 Quantized Model Evaluation & Benchmarks
```powershell
python evaluate.py       # Cross-paradigm quantized accuracy & per-class F1
python benchmark.py      # TFLite binary metadata, tensor breakdown, size report
python run_loso_eval.py  # Run Leave-One-Subject-Out generalizability evaluation
```

### 5.6 Android Physical Benchmarking Setup
- **Source:** `TinyMLBenchmark/app/src/main/java/com/example/tinymlbenchmark/`
- **Native JNI Libraries:** `tensorflowlite_jni` (lazy loaded on demand for Model 3; `tensorflowlite_flex_jni` loaded only if Model 1 or 2 is requested).
- **Execution Modes:**
  - **⚡ Burst Latency Benchmark:** 500 iterations, 30 warmups, full latency distribution (Min, Mean, Median, P90, P95, P99, Max, FPS) in < 1 sec with zero battery drain.
  - **⏱️ Real-Time Simulation:** 1.25s duty-cycle streaming simulating actual 20 Hz WISDM window delivery, running low-power sleeps between inferences to measure realistic <1% CPU and idle battery drain rate (%/hr).
  - **🔥 Timed Stress Test:** 15s/30s max load throughput testing.
- **Kinematic Simulation Engine:** `KinematicSimulator` generates realistic 11-channel WISDM windows for all 7 activity classes with live HUD activity detection display (icon, name, confidence %).
- **Metrics Collected:**
  - **Latency:** Min, Mean, Median, P90, P95, P99, Max (ms), and FPS Throughput.
  - **RAM:** Resident PSS (`Debug.MemoryInfo.totalPss`), Model Footprint Delta, Native Heap Allocated, and Java Heap Used.
  - **CPU:** Process-specific CPU % via non-blocking `/proc/self/stat` (compatible with Android 8+ SELinux restrictions).
  - **Battery & Thermal:** Battery level drop %, battery temperature (°C via `BatteryManager.EXTRA_TEMPERATURE`), and projected hourly drain (%/hr).
- **Execution:** Build APK via `./gradlew.bat assembleDebug` (outputs to `app/build/outputs/apk/debug/app-debug.apk`), install on physical device via ADB (`adb install -r app-debug.apk`).
- **Exporting Results:** Built-in "Copy Report" button formats complete metrics and comparative Markdown table to clipboard.

---

## 6. Important Engineering Rules & Gotchas

1. **Avoid TensorFlow Select Ops for Wearables:**
   - Any model using `tf.keras.layers.LSTM` or `tf.keras.layers.GRU` will fail on standard microcontrollers and will trigger the bulky `SELECT_TF_OPS` library on Android. Always prioritize Model 3 (Pure 1D-CNN) for production edge deployments.
2. **Quantization Input Scale:**
   - Model 3 uses strict INT8 inputs. When passing float test samples to `pure_cnn_quantized.tflite` in Python or Kotlin, the float tensor must be quantized via:
     $$\text{sample}_{\text{int8}} = \text{clip}\left(\text{round}\left(\frac{\text{sample}_{\text{float}}}{\text{scale}}\right) + \text{zero\_point}, -128, 127\right)$$
3. **Data Leakage Safeguard:**
   - Never use random window-level `train_test_split` without subject tracking when evaluating true real-world generalizability. Always use subject-aware cross-validation (LOSO) as implemented in `compile_loso.py` and `run_loso_eval.py`.
4. **Android AAPT Compression:**
   - `.tflite` assets must **not** be compressed in the APK (`noCompress("tflite")` in `build.gradle.kts`), allowing direct memory-mapped access (`FileChannel.map`) without heap memory bloat.
5. **Eliminating Benchmark Battery Drain & Heating:**
   - Never spin 0-delay `while` loops for minutes on end on mobile CPUs. Real HAR runs at a ~0.1% duty cycle (1 ms inference every 1,250 ms). For pure latency metrics, run fixed 500-run bursts; for power profiling, run paced duty-cycle simulation.

---

## 7. Session Maintenance & Changelog

> **Maintenance Rule:** When ending a session or after introducing significant code, data, model, or benchmark changes, update this file (`GEMINI.md`) with the new context, file locations, or findings.

### Session History
- **2026-09-17 (Initial Setup):**
  - Synthesized complete repository context.
  - Documented 11-channel kinematic pipeline, 7 activity classes, 3 model architectures, and quantization results.
  - Mapped out Android physical benchmarking harness and ADB profiling tools.
  - Established `GEMINI.md` as the persistent root context manifest for future sessions.
- **2026-09-17 (Android Benchmark Optimization & Simulation Upgrade):**
  - Diagnosed root causes of RAM bloat (premature Flex loading, boxed `ArrayList<Long>`), CPU 100% saturation (0-delay 10-minute spin loops), and battery drain.
  - Overhauled `BenchmarkEngine.kt`:
    - Implemented lazy on-demand loading of `tensorflowlite_flex_jni` (Model 3 never touches Flex Ops, saving ~40 MB RAM).
    - Replaced boxed allocations with primitive `LongArray` and low-overhead reservoir percentile calculation.
    - Implemented `KinematicSimulator` with realistic 11-channel synthetic sensor streams and activity class transitions.
    - Added non-blocking process-level CPU reader via `/proc/self/stat`.
    - Added battery temperature (°C) and discharge rate (%/hr) tracking.
    - Introduced 3 execution modes: Burst Latency Benchmark (500 runs), Real-Time HAR Duty-Cycle Simulation (1.25s intervals), and Timed Stress.
  - Redesigned `activity_main.xml` and `MainActivity.kt`:
    - Interactive spinners for model selection, execution mode, and thread count.
    - Live Activity HUD displaying real-time predicted class icon, name, confidence %, latency, and CPU.
    - Copy Report button generating ready-to-publish Markdown and comparative matrices.
  - Cleaned up Android manifest deprecations (`extractNativeLibs`, `package`) and successfully verified Gradle build (`app-debug.apk`).

