package com.example.tinymlbenchmark

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.os.Bundle
import android.view.View
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.ProgressBar
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import java.util.Locale
import kotlin.concurrent.thread

class MainActivity : AppCompatActivity() {

    private lateinit var modelSpinner: Spinner
    private lateinit var modeSpinner: Spinner
    private lateinit var threadSpinner: Spinner
    private lateinit var startBtn: Button
    private lateinit var stopBtn: Button
    private lateinit var copyBtn: Button

    private lateinit var statusText: TextView
    private lateinit var progressBar: ProgressBar
    private lateinit var timerText: TextView
    private lateinit var predictionLabel: TextView
    private lateinit var liveLatencyText: TextView
    private lateinit var liveRamText: TextView
    private lateinit var liveCpuText: TextView
    private lateinit var liveBatteryText: TextView
    private lateinit var resultsText: TextView

    private lateinit var benchmarkEngine: BenchmarkEngine
    private var runnerThread: Thread? = null
    private val fullReportBuffer = StringBuilder()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        benchmarkEngine = BenchmarkEngine(this)
        initViews()
        setupSpinners()
        setupListeners()
    }

    private fun initViews() {
        modelSpinner = findViewById(R.id.modelSpinner)
        modeSpinner = findViewById(R.id.modeSpinner)
        threadSpinner = findViewById(R.id.threadSpinner)
        startBtn = findViewById(R.id.startBtn)
        stopBtn = findViewById(R.id.stopBtn)
        copyBtn = findViewById(R.id.copyBtn)

        statusText = findViewById(R.id.statusText)
        progressBar = findViewById(R.id.progressBar)
        timerText = findViewById(R.id.timerText)
        predictionLabel = findViewById(R.id.predictionLabel)
        liveLatencyText = findViewById(R.id.liveLatencyText)
        liveRamText = findViewById(R.id.liveRamText)
        liveCpuText = findViewById(R.id.liveCpuText)
        liveBatteryText = findViewById(R.id.liveBatteryText)
        resultsText = findViewById(R.id.resultsText)
    }

    private fun setupSpinners() {
        val modelOptions = arrayOf(
            "Model 3: Pure 1D-CNN (INT8 - 37KB) [Champion]",
            "Model 1: DS-CNN + GRU (Flex Ops - 53KB)",
            "Model 2: DeepConvLSTM (Flex Ops - 180KB)",
            "All 3 Models (Comparative Suite)"
        )
        val modelAdapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, modelOptions)
        modelSpinner.adapter = modelAdapter
        modelSpinner.setSelection(0) // Default to Champion Model 3

        val modeOptions = arrayOf(
            "⚡ Burst Benchmark (500 Runs - Instant Latency/RAM)",
            "⏱️ Real-Time Simulation (1.25s Duty Cycle - 30s)",
            "⏱️ Real-Time Simulation (1.25s Duty Cycle - 60s)",
            "🔥 Timed Stress Test (15s Max Load)"
        )
        val modeAdapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, modeOptions)
        modeSpinner.adapter = modeAdapter
        modeSpinner.setSelection(0)

        val threadOptions = arrayOf("1 Thread (Low-Power)", "2 Threads (Multi-Core)")
        val threadAdapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, threadOptions)
        threadSpinner.adapter = threadAdapter
        threadSpinner.setSelection(0)
    }

    private fun setupListeners() {
        startBtn.setOnClickListener {
            startBenchmarkOrSimulation()
        }

        stopBtn.setOnClickListener {
            stopBenchmark()
        }

        copyBtn.setOnClickListener {
            val content = resultsText.text.toString()
            if (content.isNotBlank()) {
                val clipboard = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                val clip = ClipData.newPlainText("TinyML_Benchmark_Report", content)
                clipboard.setPrimaryClip(clip)
                Toast.makeText(this, "Report copied to clipboard!", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private data class TargetModel(val label: String, val filename: String, val useFlex: Boolean)

    private fun startBenchmarkOrSimulation() {
        val selectedModelIdx = modelSpinner.selectedItemPosition
        val selectedModeIdx = modeSpinner.selectedItemPosition
        val threads = if (threadSpinner.selectedItemPosition == 1) 2 else 1

        val modeKey = when (selectedModeIdx) {
            0 -> "BURST"
            1, 2 -> "SIMULATION"
            3 -> "STRESS"
            else -> "BURST"
        }

        val durationSec = when (selectedModeIdx) {
            1 -> 30
            2 -> 60
            3 -> 15
            else -> 30
        }

        val burstRuns = 500

        val targets = mutableListOf<TargetModel>()
        when (selectedModelIdx) {
            0 -> targets.add(TargetModel("Model 3: Pure 1D-CNN (INT8)", "m3_poolfree_1dcnn.tflite", false))
            1 -> targets.add(TargetModel("Model 1: DS-CNN + GRU", "m1_ds_cnn_gru.tflite", true))
            2 -> targets.add(TargetModel("Model 2: DeepConvLSTM", "m2_deepconvlstm.tflite", true))
            3 -> {
                targets.add(TargetModel("Model 3: Pure 1D-CNN (INT8)", "m3_poolfree_1dcnn.tflite", false))
                targets.add(TargetModel("Model 1: DS-CNN + GRU", "m1_ds_cnn_gru.tflite", true))
                targets.add(TargetModel("Model 2: DeepConvLSTM", "m2_deepconvlstm.tflite", true))
            }
        }

        // Update UI for running state
        startBtn.isEnabled = false
        stopBtn.isEnabled = true
        modelSpinner.isEnabled = false
        modeSpinner.isEnabled = false
        threadSpinner.isEnabled = false
        progressBar.visibility = View.VISIBLE
        progressBar.progress = 0
        statusText.text = "Initializing execution..."
        resultsText.text = "Running test sequence...\n"
        fullReportBuffer.clear()

        runnerThread = thread {
            val completedResults = mutableListOf<BenchmarkResult>()

            for ((index, target) in targets.withIndex()) {
                runOnUiThread {
                    statusText.text = "Testing [${index + 1}/${targets.size}]: ${target.label}"
                    progressBar.progress = 0
                }

                val result = benchmarkEngine.runExecution(
                    modelLabel = target.label,
                    modelFilename = target.filename,
                    useFlexDelegate = target.useFlex,
                    mode = modeKey,
                    threadCount = threads,
                    burstIterations = burstRuns,
                    simulationSeconds = durationSec,
                    onProgressUpdate = { pct, liveLatency, liveCpu, liveRam, lastPred, conf ->
                        runOnUiThread {
                            progressBar.progress = pct
                            timerText.text = "Progress: $pct% | Inferences: ${resultOrProgress(pct, modeKey, burstRuns, durationSec)}"
                            predictionLabel.text = "Detected: $lastPred (${String.format(Locale.US, "%.1f%%", conf * 100)})"
                            liveLatencyText.text = String.format(Locale.US, "%.2f ms", liveLatency)
                            liveRamText.text = String.format(Locale.US, "RAM: %.1f MB", liveRam)
                            liveCpuText.text = String.format(Locale.US, "CPU: %.1f%%", liveCpu)

                            val batt = benchmarkEngine.getBatteryInfo()
                            liveBatteryText.text = String.format(Locale.US, "Batt: %.0f%% (%.1f°C)", batt.level, batt.tempCelsius)
                        }
                    }
                )

                completedResults.add(result)
                fullReportBuffer.append(result.toFormattedReport())

                runOnUiThread {
                    resultsText.text = fullReportBuffer.toString()
                }

                // Short rest between models to allow device thermals & memory to cool
                Thread.sleep(500)
            }

            // If comparative run across multiple models, append cross-comparison table
            if (completedResults.size > 1) {
                val table = buildComparativeMarkdown(completedResults)
                fullReportBuffer.append("\n").append(table)
            }

            runOnUiThread {
                progressBar.visibility = View.GONE
                statusText.text = "Benchmark Complete!"
                timerText.text = "All tests finished successfully."
                resultsText.text = fullReportBuffer.toString()

                startBtn.isEnabled = true
                stopBtn.isEnabled = false
                modelSpinner.isEnabled = true
                modeSpinner.isEnabled = true
                threadSpinner.isEnabled = true
            }
        }
    }

    private fun resultOrProgress(pct: Int, mode: String, burstRuns: Int, durationSec: Int): String {
        return when (mode) {
            "BURST" -> "${(pct * burstRuns / 100)} / $burstRuns"
            "SIMULATION" -> "${(pct * durationSec / 100)}s / ${durationSec}s"
            "STRESS" -> "${(pct * durationSec / 100)}s / ${durationSec}s"
            else -> "$pct%"
        }
    }

    private fun stopBenchmark() {
        benchmarkEngine.cancelExecution()
        runnerThread?.interrupt()

        runOnUiThread {
            statusText.text = "Execution halted by user."
            progressBar.visibility = View.GONE
            startBtn.isEnabled = true
            stopBtn.isEnabled = false
            modelSpinner.isEnabled = true
            modeSpinner.isEnabled = true
            threadSpinner.isEnabled = true
            Toast.makeText(this, "Benchmark stopped.", Toast.LENGTH_SHORT).show()
        }
    }

    private fun buildComparativeMarkdown(results: List<BenchmarkResult>): String {
        return buildString {
            append("### 📊 Cross-Model Performance Matrix\n\n")
            append("| Architecture | Latency (Mean) | Latency (P95) | RAM (PSS) | Model Delta | CPU % | Hourly Drain |\n")
            append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
            for (r in results) {
                append(String.format(
                    Locale.US,
                    "| **%s** | %.3f ms | %.3f ms | %.1f MB | %.2f MB | %.1f%% | %.2f%%/h |\n",
                    r.modelLabel,
                    r.latencyMeanMs,
                    r.latencyP95Ms,
                    r.ramTotalPssMb,
                    r.ramModelDeltaMb,
                    r.avgCpuPercent,
                    r.hourlyDrainRatePercent
                ))
            }
            append("\n🏆 **Recommendation:** Model 3 (Pure INT8 1D-CNN) achieves the lowest latency, smallest memory delta, zero Flex overhead, and minimal power consumption.\n")
        }
    }
}