package com.valtan.visionskeleton

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.OrientationEventListener
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {

    enum class Mode { OUTLINES, SKELETON, BOTH }

    private lateinit var previewView: PreviewView
    private lateinit var overlay: OverlayView
    private lateinit var status: TextView
    private lateinit var modeButtons: Map<Mode, Button>

    private val analysisExecutor: ExecutorService = Executors.newSingleThreadExecutor()

    @Volatile private var mode = Mode.BOTH
    @Volatile private var useFrontCamera = false
    /** Clockwise turn of the phone from portrait (0, 90, 180, 270). */
    @Volatile private var deviceRotation = 0
    private lateinit var orientationListener: OrientationEventListener

    // Touched only on the analysis thread.
    /** Which outline model: 80 COCO classes (Italian labels) or YOLOE prompt-free (4585, English). */
    @Volatile private var largeVocab = true
    private var cocoModel: TfliteModel? = null
    private var cocoPre: Preprocessor? = null
    private var pfModel: TfliteModel? = null
    private var pfPre: Preprocessor? = null
    private var pfLabels: List<String> = emptyList()
    private var segModel: TfliteModel? = null
    private var poseModel: TfliteModel? = null
    private var segPre: Preprocessor? = null
    private var posePre: Preprocessor? = null
    private val cocoDecoder = SegDecoder()
    private val pfDecoder = SegDecoder(scoreThreshold = 0.25f, classAgnostic = true)
    private val poseDecoder = PoseDecoder()
    private var fps = 0f
    private var lastFrameAt = 0L

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera()
            else Toast.makeText(this, R.string.camera_denied, Toast.LENGTH_LONG).show()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        previewView = findViewById(R.id.preview)
        overlay = findViewById(R.id.overlay)
        status = findViewById(R.id.status)
        previewView.scaleType = PreviewView.ScaleType.FILL_CENTER

        modeButtons = mapOf(
            Mode.OUTLINES to findViewById(R.id.btnOutlines),
            Mode.SKELETON to findViewById(R.id.btnSkeleton),
            Mode.BOTH to findViewById(R.id.btnBoth),
        )
        modeButtons.forEach { (m, b) -> b.setOnClickListener { setMode(m) } }
        setMode(Mode.BOTH)
        val vocabButton = findViewById<Button>(R.id.btnVocab)
        fun updateVocab() { vocabButton.text = if (largeVocab) "4585" else "80" }
        updateVocab()
        vocabButton.setOnClickListener { largeVocab = !largeVocab; updateVocab(); overlay.clear() }
        findViewById<Button>(R.id.btnSwitch).setOnClickListener {
            useFrontCamera = !useFrontCamera
            overlay.clear()
            startCamera()
        }

        // The screen stays portrait, so when the phone is turned the camera frame is sideways
        // to the models. Track the physical orientation and rotate frames upright for them.
        orientationListener = object : OrientationEventListener(this) {
            override fun onOrientationChanged(orientation: Int) {
                if (orientation == ORIENTATION_UNKNOWN) return
                deviceRotation = ((orientation + 45) / 90 * 90) % 360
            }
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun setMode(m: Mode) {
        mode = m
        modeButtons.forEach { (k, b) -> b.alpha = if (k == m) 1f else 0.5f }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            // Same 4:3 aspect for preview and analysis so the overlay lines up with what you see.
            val selector43 = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .build()
            val preview = Preview.Builder().setResolutionSelector(selector43).build()
                .also { it.surfaceProvider = previewView.surfaceProvider }
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(selector43)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also { it.setAnalyzer(analysisExecutor, ::analyze) }
            val camera = if (useFrontCamera) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA
            try {
                provider.unbindAll()
                provider.bindToLifecycle(this, camera, preview, analysis)
            } catch (e: Exception) {
                Log.e(TAG, "Camera bind failed", e)
                Toast.makeText(this, e.message, Toast.LENGTH_LONG).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun ensureModels(largeVocab: Boolean) {
        if (largeVocab && pfModel == null) {
            status.post { status.text = "Carico il modello da 4585 classi…" }
            pfLabels = assets.open("seg_pf_labels.txt").bufferedReader().readLines()
            pfModel = TfliteModel(this, "seg_pf.tflite").also { pfPre = Preprocessor(it.inputSize, it.channelsFirst) }
        }
        if (!largeVocab && cocoModel == null) {
            cocoModel = TfliteModel(this, "seg.tflite").also { cocoPre = Preprocessor(it.inputSize, it.channelsFirst) }
        }
        segModel = if (largeVocab) pfModel else cocoModel
        segPre = if (largeVocab) pfPre else cocoPre
        if (poseModel == null) {
            poseModel = TfliteModel(this, "pose.tflite").also { posePre = Preprocessor(it.inputSize, it.channelsFirst) }
        }
    }

    private fun analyze(image: ImageProxy) {
        try {
            val vocab = largeVocab
            ensureModels(vocab)
            val screenFrame = uprightBitmap(image)
            val rot = deviceRotation
            val frame = rotate(screenFrame, rot)
            val back = FrameRotation(rot, screenFrame.width, screenFrame.height)
            val m = mode
            val t0 = SystemClock.elapsedRealtime()

            var segMs = 0L
            val segments = if (m != Mode.SKELETON) {
                val model = segModel!!; val pre = segPre!!
                val lb = pre.process(frame)
                val s = SystemClock.elapsedRealtime()
                val out = model.run(pre.buffer)
                segMs = SystemClock.elapsedRealtime() - s
                val decoder = if (vocab) pfDecoder else cocoDecoder
                val names = pfLabels
                val labels: (Int) -> String = if (vocab) { i -> names.getOrElse(i) { "#$i" } } else ::labelFor
                decoder.decode(out, model.inputSize, lb, labels).onEach(back::apply)
            } else emptyList()

            var poseMs = 0L
            val poses = if (m != Mode.OUTLINES) {
                val model = poseModel!!; val pre = posePre!!
                val lb = pre.process(frame)
                val s = SystemClock.elapsedRealtime()
                val out = model.run(pre.buffer)
                poseMs = SystemClock.elapsedRealtime() - s
                poseDecoder.decode(out, model.inputSize, lb).onEach(back::apply)
            } else emptyList()

            overlay.show(FrameResult(screenFrame.width, screenFrame.height, useFrontCamera, segments, poses, rot))

            val now = SystemClock.elapsedRealtime()
            if (lastFrameAt > 0) {
                val inst = 1000f / (now - lastFrameAt).coerceAtLeast(1)
                fps = if (fps == 0f) inst else fps * 0.9f + inst * 0.1f
            }
            lastFrameAt = now
            val text = buildString {
                append("%.1f fps  ·  %d ms totali\n".format(fps, now - t0))
                if (m != Mode.SKELETON) append("contorni (${if (vocab) 4585 else 80}): ${segModel!!.accelerator} ${segMs} ms  ·  oggetti ${segments.size}\n")
                if (m != Mode.OUTLINES) append("scheletro: ${poseModel!!.accelerator} ${poseMs} ms  ·  persone ${poses.size}")
            }.trimEnd()
            status.post { status.text = text }
        } catch (t: Throwable) {
            Log.e(TAG, "Analysis failed", t)
            status.post { status.text = "Errore: ${t.message}" }
        } finally {
            image.close()
        }
    }

    private fun uprightBitmap(image: ImageProxy): Bitmap =
        rotate(image.toBitmap(), image.imageInfo.rotationDegrees)

    private fun rotate(bmp: Bitmap, degrees: Int): Bitmap {
        if (degrees == 0) return bmp
        val m = Matrix().apply { postRotate(degrees.toFloat()) }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
    }

    override fun onResume() {
        super.onResume()
        if (orientationListener.canDetectOrientation()) orientationListener.enable()
    }

    override fun onPause() {
        super.onPause()
        orientationListener.disable()
    }

    override fun onDestroy() {
        super.onDestroy()
        analysisExecutor.execute {
            cocoModel?.close(); pfModel?.close(); poseModel?.close()
            cocoModel = null; pfModel = null; segModel = null; poseModel = null
        }
        analysisExecutor.shutdown()
    }

    companion object { private const val TAG = "VisionSkeleton" }
}
