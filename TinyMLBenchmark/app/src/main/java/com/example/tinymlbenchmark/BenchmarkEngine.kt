package com.example.tinymlbenchmark

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Debug
import android.os.SystemClock
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.flex.FlexDelegate
import java.io.FileInputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.Locale
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random

// ---------------------------------------------------------------------------
// Lazy Native Library Loader - prevents loading bulky Flex library prematurely
// ---------------------------------------------------------------------------
object NativeLibLoader {
    private const val TAG = "NativeLibLoader"
    private var nativeTfLoaded = false
    private var flexLoaded = false

    @Synchronized
    fun loadNativeTf(): Boolean {
        if (!nativeTfLoaded) {
            try {
                System.loadLibrary("tensorflowlite_jni")
                nativeTfLoaded = true
                Log.i(TAG, "Native tensorflowlite_jni loaded successfully.")
            } catch (e: Throwable) {
                Log.e(TAG, "Failed to load tensorflowlite_jni: ${e.message}")
            }
        }
        return nativeTfLoaded
    }

    @Synchronized
    fun loadFlex(): Boolean {
        if (!flexLoaded) {
            loadNativeTf()
            try {
                System.loadLibrary("tensorflowlite_flex_jni")
                flexLoaded = true
                Log.i(TAG, "Native tensorflowlite_flex_jni loaded on-demand for Flex Ops.")
            } catch (e: Throwable) {
                Log.e(TAG, "Failed to load tensorflowlite_flex_jni: ${e.message}")
            }
        }
        return flexLoaded
    }
}

// ---------------------------------------------------------------------------
// Realistic 11-Channel Kinematic Data Simulator for WISDM Activity Streams
// ---------------------------------------------------------------------------
object KinematicSimulator {
    val ACTIVITY_NAMES = arrayOf(
        "Walking",              // Class 0
        "Jogging",              // Class 1
        "Stairs",               // Class 2
        "Sitting",              // Class 3
        "Standing",             // Class 4
        "Postural Transition",  // Class 5
        "Not-On-Body Anomaly"   // Class 6
    )

    val ACTIVITY_ICONS = arrayOf("🚶", "🏃", "🪜", "🪑", "🧍", "🔄", "📱")

    /**
     * Generates a realistic 50x11 kinematic window (2.5s @ 20Hz) matching the
     * 11 channels of the production HAR pipeline:
     * [0:3] Raw Accel (x,y,z)
     * [3]   Accel SMV (magnitude)
     * [4]   Body Accel Magnitude (high-pass filtered)
     * [5]   Tilt Angle (pitch)
     * [6:9] Raw Gyro (x,y,z)
     * [9]   Gyro SMV (magnitude)
     * [10]  Body Gyro Magnitude
     */
    fun generateWindow(activityIndex: Int, stepOffset: Int = 0): FloatArray {
        val window = FloatArray(50 * 11)
        val rng = Random(42 + activityIndex * 1000 + stepOffset)

        for (i in 0 until 50) {
            val t = (stepOffset + i) * 0.05f // 20 Hz -> 50ms per step
            val rowOffset = i * 11

            var ax = 0f
            var ay = 9.81f
            var az = 0f
            var gx = 0f
            var gy = 0f
            var gz = 0f

            when (activityIndex % 7) {
                0 -> { // Walking (~1.8 Hz step frequency)
                    val stepPhase = (2.0 * Math.PI * 1.8 * t).toFloat()
                    ax = 0.8f * sin(stepPhase) + (rng.nextFloat() - 0.5f) * 0.3f
                    ay = 9.81f + 2.4f * cos(stepPhase) + (rng.nextFloat() - 0.5f) * 0.4f
                    az = 1.1f * sin(stepPhase + 0.8f) + (rng.nextFloat() - 0.5f) * 0.3f
                    gx = 0.6f * cos(stepPhase) + (rng.nextFloat() - 0.5f) * 0.2f
                    gy = 0.4f * sin(stepPhase) + (rng.nextFloat() - 0.5f) * 0.2f
                    gz = 0.9f * cos(stepPhase + 0.4f) + (rng.nextFloat() - 0.5f) * 0.2f
                }
                1 -> { // Jogging (~2.8 Hz step frequency, higher amplitude)
                    val stepPhase = (2.0 * Math.PI * 2.8 * t).toFloat()
                    ax = 2.2f * sin(stepPhase) + (rng.nextFloat() - 0.5f) * 0.8f
                    ay = 9.81f + 7.5f * cos(stepPhase) + (rng.nextFloat() - 0.5f) * 1.2f
                    az = 3.0f * sin(stepPhase + 0.6f) + (rng.nextFloat() - 0.5f) * 0.9f
                    gx = 1.8f * cos(stepPhase) + (rng.nextFloat() - 0.5f) * 0.4f
                    gy = 1.2f * sin(stepPhase) + (rng.nextFloat() - 0.5f) * 0.4f
                    gz = 2.4f * cos(stepPhase + 0.3f) + (rng.nextFloat() - 0.5f) * 0.5f
                }
                2 -> { // Stairs (~1.2 Hz stepping, vertical impulses)
                    val stepPhase = (2.0 * Math.PI * 1.2 * t).toFloat()
                    ax = 0.5f * sin(stepPhase) + (rng.nextFloat() - 0.5f) * 0.4f
                    ay = 9.81f + 3.8f * cos(stepPhase) + (rng.nextFloat() - 0.5f) * 0.6f
                    az = 1.8f * sin(stepPhase) + (rng.nextFloat() - 0.5f) * 0.5f
                    gx = 0.4f * cos(stepPhase) + (rng.nextFloat() - 0.5f) * 0.2f
                    gy = 0.3f * sin(stepPhase) + (rng.nextFloat() - 0.5f) * 0.2f
                    gz = 0.5f * cos(stepPhase) + (rng.nextFloat() - 0.5f) * 0.2f
                }
                3 -> { // Sitting (stable, near 1g gravity vector, low micro-vibrations)
                    ax = 0.1f + (rng.nextFloat() - 0.5f) * 0.08f
                    ay = 9.75f + (rng.nextFloat() - 0.5f) * 0.08f
                    az = 0.3f + (rng.nextFloat() - 0.5f) * 0.08f
                    gx = (rng.nextFloat() - 0.5f) * 0.02f
                    gy = (rng.nextFloat() - 0.5f) * 0.02f
                    gz = (rng.nextFloat() - 0.5f) * 0.02f
                }
                4 -> { // Standing (upright posture, minimal tremor)
                    ax = (rng.nextFloat() - 0.5f) * 0.05f
                    ay = 9.81f + (rng.nextFloat() - 0.5f) * 0.06f
                    az = 0.1f + (rng.nextFloat() - 0.5f) * 0.05f
                    gx = (rng.nextFloat() - 0.5f) * 0.015f
                    gy = (rng.nextFloat() - 0.5f) * 0.015f
                    gz = (rng.nextFloat() - 0.5f) * 0.015f
                }
                5 -> { // Postural Transition (large dynamic tilt rotation)
                    val transProgress = (i / 50.0f)
                    val pitch = transProgress * 1.2f
                    ax = 4.0f * sin(pitch) + (rng.nextFloat() - 0.5f) * 0.2f
                    ay = 9.81f * cos(pitch) + (rng.nextFloat() - 0.5f) * 0.2f
                    az = 2.0f * sin(pitch) + (rng.nextFloat() - 0.5f) * 0.2f
                    gx = 1.1f * sin(transProgress * 3.14f) + (rng.nextFloat() - 0.5f) * 0.1f
                    gy = 0.8f * sin(transProgress * 3.14f) + (rng.nextFloat() - 0.5f) * 0.1f
                    gz = 0.4f * sin(transProgress * 3.14f) + (rng.nextFloat() - 0.5f) * 0.1f
                }
                6 -> { // Not-On-Body Anomaly (flat stationary surface, unit gravity, zero gyro)
                    ax = 0.0f + (rng.nextFloat() - 0.5f) * 0.02f
                    ay = 9.81f + (rng.nextFloat() - 0.5f) * 0.02f
                    az = 0.0f + (rng.nextFloat() - 0.5f) * 0.02f
                    gx = (rng.nextFloat() - 0.5f) * 0.005f
                    gy = (rng.nextFloat() - 0.5f) * 0.005f
                    gz = (rng.nextFloat() - 0.5f) * 0.005f
                }
            }

            // Compute derived kinematic features
            val accMag = sqrt(ax * ax + ay * ay + az * az)
            val gyroMag = sqrt(gx * gx + gy * gy + gz * gz)
            val bodyAccMag = max(0f, accMag - 9.81f)
            val tiltAngle = if (accMag > 1e-4f) kotlin.math.acos(min(1.0f, max(-1.0f, ay / accMag))) else 0f
            val gyroBodyMag = gyroMag * 0.85f

            // Fill 11 columns
            window[rowOffset + 0] = ax
            window[rowOffset + 1] = ay
            window[rowOffset + 2] = az
            window[rowOffset + 3] = accMag
            window[rowOffset + 4] = bodyAccMag
            window[rowOffset + 5] = tiltAngle
            window[rowOffset + 6] = gx
            window[rowOffset + 7] = gy
            window[rowOffset + 8] = gz
            window[rowOffset + 9] = gyroMag
            window[rowOffset + 10] = gyroBodyMag
        }

        return window
    }
}

// ---------------------------------------------------------------------------
// Benchmark and Simulation Result Data Structure
// ---------------------------------------------------------------------------
data class BenchmarkResult(
    val modelLabel: String,
    val modelFile: String,
    val mode: String,
    val threadCount: Int,
    val totalIterations: Int,
    val latencyMeanMs: Double,
    val latencyMedianMs: Double,
    val latencyP90Ms: Double,
    val latencyP95Ms: Double,
    val latencyP99Ms: Double,
    val latencyMinMs: Double,
    val latencyMaxMs: Double,
    val throughputFps: Double,
    val ramTotalPssMb: Double,
    val ramModelDeltaMb: Double,
    val nativeHeapMb: Double,
    val javaHeapMb: Double,
    val avgCpuPercent: Double,
    val batteryDropPercent: Float,
    val batteryTempCelsius: Float,
    val hourlyDrainRatePercent: Double,
    val lastPrediction: String,
    val lastConfidence: Float
) {
    fun toFormattedReport(): String {
        return buildString {
            append("====================================================\n")
            append("  MODEL: $modelLabel\n")
            append("  BINARY: $modelFile | MODE: $mode | THREADS: $threadCount\n")
            append("====================================================\n")
            append(String.format(Locale.US, "Latency (Mean)   : %7.3f ms\n", latencyMeanMs))
            append(String.format(Locale.US, "Latency (Median) : %7.3f ms (P50)\n", latencyMedianMs))
            append(String.format(Locale.US, "Latency (P90)    : %7.3f ms\n", latencyP90Ms))
            append(String.format(Locale.US, "Latency (P95)    : %7.3f ms\n", latencyP95Ms))
            append(String.format(Locale.US, "Latency (P99)    : %7.3f ms\n", latencyP99Ms))
            append(String.format(Locale.US, "Latency (Min/Max): %7.3f ms / %7.3f ms\n", latencyMinMs, latencyMaxMs))
            append(String.format(Locale.US, "Throughput       : %7.1f inferences/sec\n", throughputFps))
            append("----------------------------------------------------\n")
            append(String.format(Locale.US, "Total App PSS RAM: %7.2f MB\n", ramTotalPssMb))
            append(String.format(Locale.US, "Model Footprint  : %7.2f MB (Delta)\n", ramModelDeltaMb))
            append(String.format(Locale.US, "Native Heap Alloc: %7.2f MB\n", nativeHeapMb))
            append(String.format(Locale.US, "Java Heap Used   : %7.2f MB\n", javaHeapMb))
            append("----------------------------------------------------\n")
            append(String.format(Locale.US, "App CPU Usage    : %7.2f%%\n", avgCpuPercent))
            append(String.format(Locale.US, "Battery Drop     : %7.4f%%\n", batteryDropPercent))
            append(String.format(Locale.US, "Battery Temp     : %7.1f °C\n", batteryTempCelsius))
            append(String.format(Locale.US, "Est. Drain Rate  : %7.2f%% / hour\n", hourlyDrainRatePercent))
            append(String.format(Locale.US, "Total Inferences : %d\n", totalIterations))
            append("Last Activity    : $lastPrediction (${String.format(Locale.US, "%.1f%%", lastConfidence * 100)})\n")
            append("----------------------------------------------------\n\n")
        }
    }
}

// ---------------------------------------------------------------------------
// BenchmarkEngine: Master Hardware Profiler and Simulation Harness
// ---------------------------------------------------------------------------
class BenchmarkEngine(private val context: Context) {

    private val TAG = "TINYML_ENGINE"

    @Volatile
    private var isCancelled = false

    fun cancelExecution() {
        isCancelled = true
    }

    // -----------------------------------------------------------------------
    // Memory & Hardware Telemetry Utilities
    // -----------------------------------------------------------------------
    fun getRamUsagePss(): Long {
        val memoryInfo = Debug.MemoryInfo()
        Debug.getMemoryInfo(memoryInfo)
        return memoryInfo.totalPss.toLong() // In KB
    }

    fun getNativeHeapMb(): Double {
        return Debug.getNativeHeapAllocatedSize() / (1024.0 * 1024.0)
    }

    fun getJavaHeapMb(): Double {
        val rt = Runtime.getRuntime()
        return (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
    }

    data class BatteryInfo(val level: Float, val tempCelsius: Float, val voltageMv: Int)

    fun getBatteryInfo(): BatteryInfo {
        return try {
            val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            val rawLevel = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
            val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, -1) ?: -1
            val levelPct = if (scale > 0 && rawLevel >= 0) (rawLevel / scale.toFloat()) * 100f else 0f
            val tempTenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0
            val voltage = intent?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0) ?: 0
            BatteryInfo(levelPct, tempTenths / 10.0f, voltage)
        } catch (e: Exception) {
            Log.e(TAG, "Error reading battery status: ${e.message}")
            BatteryInfo(0f, 0f, 0)
        }
    }

    /**
     * Non-blocking CPU measurement using /proc/self/stat to avoid SELinux
     * restrictions on Android 8+ devices.
     */
    private var lastProcessCpuTime: Long = 0
    private var lastAppWallTime: Long = 0

    fun getProcessCpuUsage(): Double {
        return try {
            val reader = RandomAccessFile("/proc/self/stat", "r")
            val line = reader.readLine() ?: return 0.0
            reader.close()

            val parts = line.split(" ")
            if (parts.size < 15) return 0.0

            // utime = index 13, stime = index 14
            val utime = parts[13].toLong()
            val stime = parts[14].toLong()
            val currentProcessCpuTime = utime + stime
            val currentWallTime = SystemClock.elapsedRealtime()

            if (lastProcessCpuTime == 0L || lastAppWallTime == 0L) {
                lastProcessCpuTime = currentProcessCpuTime
                lastAppWallTime = currentWallTime
                return 0.0
            }

            val cpuDelta = currentProcessCpuTime - lastProcessCpuTime
            val wallDelta = currentWallTime - lastAppWallTime

            lastProcessCpuTime = currentProcessCpuTime
            lastAppWallTime = currentWallTime

            if (wallDelta <= 0) return 0.0

            // 100 jiffies/sec standard on Linux/Android ARM
            val numCores = max(1, Runtime.getRuntime().availableProcessors())
            val usage = (cpuDelta.toDouble() * 10.0) / (wallDelta.toDouble() * numCores)
            min(100.0, max(0.0, usage * 100.0))
        } catch (e: Exception) {
            0.0
        }
    }

    private fun loadModelFile(modelPath: String): ByteBuffer {
        val fileDescriptor = context.assets.openFd(modelPath)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = fileDescriptor.startOffset
        val declaredLength = fileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }

    // -----------------------------------------------------------------------
    // Execution Harness Supporting BURST, SIMULATION, and STRESS Modes
    // -----------------------------------------------------------------------
    fun runExecution(
        modelLabel: String,
        modelFilename: String,
        useFlexDelegate: Boolean,
        mode: String,               // "BURST", "SIMULATION", "STRESS"
        threadCount: Int = 1,
        burstIterations: Int = 500,
        simulationSeconds: Int = 30,
        onProgressUpdate: ((progressPct: Int, liveLatencyMs: Double, liveCpu: Double, liveRamMb: Double, lastPrediction: String, confidence: Float) -> Unit)? = null
    ): BenchmarkResult {
        isCancelled = false

        // 1. Ensure appropriate native libraries are loaded
        if (useFlexDelegate) {
            NativeLibLoader.loadFlex()
        } else {
            NativeLibLoader.loadNativeTf()
        }

        // Garbage collection sweep to stabilize starting baseline
        System.gc()
        Thread.sleep(150)

        val initialBattery = getBatteryInfo()
        val initialRamPss = getRamUsagePss()
        val initialWallTime = System.currentTimeMillis()

        val options = Interpreter.Options().apply {
            setNumThreads(threadCount)
            setUseXNNPACK(true)
        }

        var flexDelegate: FlexDelegate? = null
        if (useFlexDelegate) {
            try {
                flexDelegate = FlexDelegate()
                options.addDelegate(flexDelegate)
                Log.i(TAG, "FlexDelegate attached for $modelFilename")
            } catch (e: Throwable) {
                Log.e(TAG, "FlexDelegate failed: ${e.message}")
            }
        }

        var interpreter: Interpreter? = null

        try {
            val modelBuffer = loadModelFile(modelFilename)
            interpreter = Interpreter(modelBuffer, options)

            val inputTensor = interpreter.getInputTensor(0)
            val outputTensor = interpreter.getOutputTensor(0)

            val isInputInt8 = inputTensor.dataType() == org.tensorflow.lite.DataType.INT8
            val isOutputInt8 = outputTensor.dataType() == org.tensorflow.lite.DataType.INT8

            val inputQuant = inputTensor.quantizationParams()
            val inputScale = if (inputQuant != null && inputQuant.scale != 0f) inputQuant.scale else 1.0f
            val inputZeroPoint = inputQuant?.zeroPoint ?: 0

            val outputQuant = outputTensor.quantizationParams()
            val outputScale = if (outputQuant != null && outputQuant.scale != 0f) outputQuant.scale else 1.0f
            val outputZeroPoint = outputQuant?.zeroPoint ?: 0

            val inputBytes = inputTensor.numBytes()
            val outputBytes = outputTensor.numBytes()

            val inputBuffer = ByteBuffer.allocateDirect(inputBytes).order(ByteOrder.nativeOrder())
            val outputBuffer = ByteBuffer.allocateDirect(outputBytes).order(ByteOrder.nativeOrder())

            // Measure RAM after model allocation
            val loadedRamPss = getRamUsagePss()
            val modelFootprintMb = max(0.0, (loadedRamPss - initialRamPss) / 1024.0)

            // Helper to populate input buffer with realistic simulated window
            fun prepareInputWindow(activityIdx: Int, step: Int) {
                inputBuffer.rewind()
                val windowData = KinematicSimulator.generateWindow(activityIdx, step)

                if (isInputInt8) {
                    for (v in windowData) {
                        val quantVal = (v / inputScale).roundToInt() + inputZeroPoint
                        val clamped = min(127, max(-128, quantVal)).toByte()
                        inputBuffer.put(clamped)
                    }
                } else {
                    for (v in windowData) {
                        inputBuffer.putFloat(v)
                    }
                }
            }

            // Helper to extract prediction and confidence from output buffer
            fun parseOutput(): Pair<Int, Float> {
                outputBuffer.rewind()
                var maxVal = -1e9f
                var maxIdx = 0

                if (isOutputInt8) {
                    for (i in 0 until 7) {
                        val b = outputBuffer.get()
                        val dequant = (b.toInt() - outputZeroPoint) * outputScale
                        if (dequant > maxVal) {
                            maxVal = dequant
                            maxIdx = i
                        }
                    }
                } else {
                    for (i in 0 until 7) {
                        val prob = outputBuffer.float
                        if (prob > maxVal) {
                            maxVal = prob
                            maxIdx = i
                        }
                    }
                }
                return Pair(maxIdx, maxVal)
            }

            // --- WARMUP (30 runs to prime JIT & caches) ---
            prepareInputWindow(0, 0)
            for (w in 0 until 30) {
                inputBuffer.rewind()
                outputBuffer.rewind()
                interpreter.run(inputBuffer, outputBuffer)
            }

            val maxSamples = 20_000
            val latenciesNanos = LongArray(maxSamples)
            var sampleCount = 0

            var totalIterations = 0
            val cpuReadings = mutableListOf<Double>()
            var lastPredictedActivity = "--"
            var lastPredictedConfidence = 0.0f

            when (mode) {
                "BURST" -> {
                    // Fast benchmark without thread sleep to measure maximum throughput & pure latency
                    val targetRuns = max(10, burstIterations)
                    for (iter in 0 until targetRuns) {
                        if (isCancelled) break

                        prepareInputWindow(iter % 7, iter)
                        inputBuffer.rewind()
                        outputBuffer.rewind()

                        val tStart = System.nanoTime()
                        interpreter.run(inputBuffer, outputBuffer)
                        val tEnd = System.nanoTime()

                        val dur = tEnd - tStart
                        if (sampleCount < maxSamples) {
                            latenciesNanos[sampleCount++] = dur
                        }
                        totalIterations++

                        if (iter % 100 == 0 || iter == targetRuns - 1) {
                            val (actIdx, conf) = parseOutput()
                            lastPredictedActivity = "${KinematicSimulator.ACTIVITY_ICONS[actIdx]} ${KinematicSimulator.ACTIVITY_NAMES[actIdx]}"
                            lastPredictedConfidence = conf

                            val cpu = getProcessCpuUsage()
                            if (cpu > 0.0) cpuReadings.add(cpu)

                            val pct = ((iter.toDouble() / targetRuns) * 100).toInt()
                            val liveLatencyMs = dur / 1_000_000.0
                            val liveRamMb = getRamUsagePss() / 1024.0

                            onProgressUpdate?.invoke(pct, liveLatencyMs, cpu, liveRamMb, lastPredictedActivity, lastPredictedConfidence)
                        }
                    }
                }

                "SIMULATION" -> {
                    // Realistic Edge Duty-Cycle Simulation:
                    // WISDM 50-step window (2.5s) with 50% overlap arrives every 1,250 ms.
                    // Models process in <1ms, then sleep for remainder of window step.
                    val targetMs = simulationSeconds * 1000L
                    val simStart = System.currentTimeMillis()
                    val windowStepIntervalMs = 1250L // 1.25 seconds between window arrivals

                    var windowCounter = 0
                    while (System.currentTimeMillis() - simStart < targetMs && !isCancelled) {
                        val currentActivityIdx = (windowCounter / 6) % 7 // Switch activity every ~7.5 seconds
                        prepareInputWindow(currentActivityIdx, windowCounter * 25)

                        inputBuffer.rewind()
                        outputBuffer.rewind()

                        val tStart = System.nanoTime()
                        interpreter.run(inputBuffer, outputBuffer)
                        val tEnd = System.nanoTime()

                        val dur = tEnd - tStart
                        if (sampleCount < maxSamples) {
                            latenciesNanos[sampleCount++] = dur
                        }
                        totalIterations++

                        val (actIdx, conf) = parseOutput()
                        lastPredictedActivity = "${KinematicSimulator.ACTIVITY_ICONS[actIdx]} ${KinematicSimulator.ACTIVITY_NAMES[actIdx]}"
                        lastPredictedConfidence = conf

                        val elapsed = System.currentTimeMillis() - simStart
                        val pct = min(100, ((elapsed.toDouble() / targetMs) * 100).toInt())
                        val liveLatencyMs = dur / 1_000_000.0
                        val cpu = getProcessCpuUsage()
                        if (cpu > 0.0) cpuReadings.add(cpu)
                        val liveRamMb = getRamUsagePss() / 1024.0

                        onProgressUpdate?.invoke(pct, liveLatencyMs, cpu, liveRamMb, lastPredictedActivity, lastPredictedConfidence)

                        windowCounter++

                        // Low-power sleep to simulate real-time sensor delivery duty-cycle
                        val inferenceMs = dur / 1_000_000L
                        val sleepDuration = max(10L, windowStepIntervalMs - inferenceMs)
                        try {
                            Thread.sleep(sleepDuration)
                        } catch (e: InterruptedException) {
                            break
                        }
                    }
                }

                "STRESS" -> {
                    // Continuous throughput test over fixed duration (e.g. 15-30 seconds)
                    val targetMs = simulationSeconds * 1000L
                    val stressStart = System.currentTimeMillis()

                    while (System.currentTimeMillis() - stressStart < targetMs && !isCancelled) {
                        prepareInputWindow(totalIterations % 7, totalIterations)

                        inputBuffer.rewind()
                        outputBuffer.rewind()

                        val tStart = System.nanoTime()
                        interpreter.run(inputBuffer, outputBuffer)
                        val tEnd = System.nanoTime()

                        val dur = tEnd - tStart
                        if (sampleCount < maxSamples) {
                            latenciesNanos[sampleCount++] = dur
                        }
                        totalIterations++

                        if (totalIterations % 250 == 0) {
                            val (actIdx, conf) = parseOutput()
                            lastPredictedActivity = "${KinematicSimulator.ACTIVITY_ICONS[actIdx]} ${KinematicSimulator.ACTIVITY_NAMES[actIdx]}"
                            lastPredictedConfidence = conf

                            val cpu = getProcessCpuUsage()
                            if (cpu > 0.0) cpuReadings.add(cpu)

                            val elapsed = System.currentTimeMillis() - stressStart
                            val pct = min(100, ((elapsed.toDouble() / targetMs) * 100).toInt())
                            val liveLatencyMs = dur / 1_000_000.0
                            val liveRamMb = getRamUsagePss() / 1024.0

                            onProgressUpdate?.invoke(pct, liveLatencyMs, cpu, liveRamMb, lastPredictedActivity, lastPredictedConfidence)
                        }
                    }
                }
            }

            // ---------------------------------------------------------------
            // Final Metric Synthesis & Statistics
            // ---------------------------------------------------------------
            val finalWallTime = System.currentTimeMillis()
            val totalElapsedSec = max(0.001, (finalWallTime - initialWallTime) / 1000.0)
            val finalBattery = getBatteryInfo()
            val finalRamPss = getRamUsagePss()

            // Calculate latency statistics from primitive sample array
            latenciesNanos.sort(0, sampleCount)

            fun percentile(p: Double): Double {
                if (sampleCount == 0) return 0.0
                val index = ((sampleCount - 1) * p).toInt()
                return latenciesNanos[index] / 1_000_000.0
            }

            val latencyMinMs = if (sampleCount > 0) latenciesNanos[0] / 1_000_000.0 else 0.0
            val latencyMaxMs = if (sampleCount > 0) latenciesNanos[sampleCount - 1] / 1_000_000.0 else 0.0
            val latencyMedianMs = percentile(0.50)
            val latencyP90Ms = percentile(0.90)
            val latencyP95Ms = percentile(0.95)
            val latencyP99Ms = percentile(0.99)

            var sumNanos = 0.0
            for (k in 0 until sampleCount) {
                sumNanos += latenciesNanos[k]
            }
            val latencyMeanMs = if (sampleCount > 0) (sumNanos / sampleCount) / 1_000_000.0 else 0.0
            val throughputFps = totalIterations / totalElapsedSec

            val avgCpu = if (cpuReadings.isNotEmpty()) cpuReadings.average() else getProcessCpuUsage()
            val batteryDrop = max(0.0f, initialBattery.level - finalBattery.level)
            val hourlyDrainRate = (batteryDrop / (totalElapsedSec / 3600.0))

            return BenchmarkResult(
                modelLabel = modelLabel,
                modelFile = modelFilename,
                mode = mode,
                threadCount = threadCount,
                totalIterations = totalIterations,
                latencyMeanMs = latencyMeanMs,
                latencyMedianMs = latencyMedianMs,
                latencyP90Ms = latencyP90Ms,
                latencyP95Ms = latencyP95Ms,
                latencyP99Ms = latencyP99Ms,
                latencyMinMs = latencyMinMs,
                latencyMaxMs = latencyMaxMs,
                throughputFps = throughputFps,
                ramTotalPssMb = finalRamPss / 1024.0,
                ramModelDeltaMb = modelFootprintMb,
                nativeHeapMb = getNativeHeapMb(),
                javaHeapMb = getJavaHeapMb(),
                avgCpuPercent = avgCpu,
                batteryDropPercent = batteryDrop,
                batteryTempCelsius = finalBattery.tempCelsius,
                hourlyDrainRatePercent = hourlyDrainRate,
                lastPrediction = lastPredictedActivity,
                lastConfidence = lastPredictedConfidence
            )

        } catch (e: Exception) {
            Log.e(TAG, "Benchmark failed for $modelFilename: ${e.message}", e)
            return BenchmarkResult(
                modelLabel = modelLabel,
                modelFile = modelFilename,
                mode = mode,
                threadCount = threadCount,
                totalIterations = 0,
                latencyMeanMs = 0.0,
                latencyMedianMs = 0.0,
                latencyP90Ms = 0.0,
                latencyP95Ms = 0.0,
                latencyP99Ms = 0.0,
                latencyMinMs = 0.0,
                latencyMaxMs = 0.0,
                throughputFps = 0.0,
                ramTotalPssMb = 0.0,
                ramModelDeltaMb = 0.0,
                nativeHeapMb = 0.0,
                javaHeapMb = 0.0,
                avgCpuPercent = 0.0,
                batteryDropPercent = 0.0f,
                batteryTempCelsius = 0.0f,
                hourlyDrainRatePercent = 0.0,
                lastPrediction = "Error: ${e.message}",
                lastConfidence = 0.0f
            )
        } finally {
            interpreter?.close()
            flexDelegate?.close()
            System.gc()
        }
    }
}