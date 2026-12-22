package xyz.nexpid.kirkify.engine

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import ai.onnxruntime.providers.NNAPIFlags
import android.content.Context
import android.graphics.Bitmap
import androidx.core.graphics.createBitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import xyz.nexpid.kirkify.data.ModelManager
import xyz.nexpid.kirkify.data.ModelSpec
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.ShortBuffer
import java.util.EnumSet
import kotlin.math.max
import kotlin.math.min

/**
 * Pure-Kotlin ONNX Runtime face detection (SCRFD det_500m), recognition (w600k_r50),
 * swapping (inswapper_128), and HD enhancement (gfpgan_1.4_fp16).
 */
class OnnxFaceEngine(
    private val context: Context,
    private val modelManager: ModelManager,
) {
    private val mutex = Mutex()
    private val env: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }

    private var detSession: OrtSession? = null
    private var recSession: OrtSession? = null
    private var recognitionOnCpu = false
    private var swapSession: OrtSession? = null
    private var enhSession: OrtSession? = null
    private var loadedBackend: AiBackend? = null
    private var emapMatrix: FloatArray? = null

    // Cached projected source latent (avoids 262k matmul on every video frame)
    private var cachedLatentSource: FloatArray? = null
    private var cachedLatentResult: FloatArray? = null

    // Reusable scratch buffers guarded by [mutex] to eliminate multi-MB per-frame GC during video
    // Detector and recognition run sequentially. Both swap inputs must stay live together.
    private val pasteBuffer = FaceMath.PasteBuffer()
    private val imageInput = DirectFloatInput()
    private var pinned: SwapBuffers? = null
    private val filterPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private var detCanvasBmp: Bitmap? = null
    private val detOutputs = arrayOfNulls<FloatArray>(9)
    private var detPixels: IntArray = IntArray(0)
    private var detInputData: FloatArray = FloatArray(0)
    private var recCropBmp: Bitmap? = null
    private val recPixels = IntArray(112 * 112)
    private val recBlob = FloatArray(3 * 112 * 112)
    private var swapCropBmp: Bitmap? = null
    private val swapPixels = IntArray(128 * 128)
    private val swapBlob = FloatArray(3 * 128 * 128)
    private val swapOutPx = IntArray(128 * 128)
    private var enhCropBmp: Bitmap? = null
    private var enhHalfInput: ShortBuffer? = null
    private var enhPixels: IntArray? = null
    private var enhOutPx: IntArray? = null
    private var enhFloatBlob: FloatArray? = null
    private var enhHalfBlob: ShortArray? = null

    private val _activeBackend = MutableStateFlow("Nenahráno")
    val activeBackendState: StateFlow<String> = _activeBackend.asStateFlow()
    var activeBackendReport: String
        get() = _activeBackend.value
        private set(value) { _activeBackend.value = value }
    private val profiler = OrtProfile(context.cacheDir)
    @Volatile private var cpuThreadOverride: Int = 0
    fun setCpuThreads(override: Int) { cpuThreadOverride = override }
    private val activeCpuThreads: Int get() = CpuPlan.resolveThreads(cpuThreadOverride)
    internal val swapNodes get() = profiler.report
    internal fun runtimeInfo(): String = runCatching {
        "ORT ${env.version} • ${OrtEnvironment.getAvailableProviders().joinToString()}"
    }.getOrDefault("Výpis providerů není dostupný")

    suspend fun unload() = withContext(Dispatchers.Default) {
        mutex.withLock { unloadLocked() }
    }

    private fun unloadLocked() {
        closeSession(detSession)
        closeSession(recSession)
        closeSession(swapSession)
        closeSession(enhSession)
        detSession = null
        recSession = null
        swapSession = null
        enhSession = null
        loadedBackend = null
        cachedLatentSource = null
        cachedLatentResult = null
        activeBackendReport = "Nenahráno"
    }

    private fun buildSessionOptions(
        backend: AiBackend,
        dynamicShapes: Boolean,
        strict: Boolean = false,
    ): Pair<OrtSession.SessionOptions, String> {
        val opts = OrtSession.SessionOptions()
        // Enable CPU graph fusions for SCRFD too. Session creation can retry with BASIC_OPT.
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        val cores = activeCpuThreads
        opts.setIntraOpNumThreads(cores)
        opts.setInterOpNumThreads(1)
        opts.addConfigEntry("session.intra_op.allow_spinning", "0")

        // Keep the dynamic SCRFD detector on CPU to avoid dynamic-shape shader failures.
        if (dynamicShapes) {
            return opts to "CPU (${cores}t)"
        }

        val chosen = if (strict && backend != AiBackend.CPU) {
            val label = tryAttachAccelerator(opts, listOf(backend), cores)
            if (label.startsWith("CPU")) {
                opts.close()
                error("Nedostupné")
            }
            label
        } else when (backend) {
            AiBackend.AUTO -> tryAttachAccelerator(opts, listOf(AiBackend.GPU, AiBackend.XNNPACK), cores)
            AiBackend.GPU_FP16, AiBackend.GPU -> tryAttachAccelerator(opts, listOf(AiBackend.GPU), cores)
            AiBackend.QNN -> tryAttachAccelerator(opts, listOf(AiBackend.QNN, AiBackend.GPU, AiBackend.XNNPACK), cores)
            AiBackend.NNAPI -> tryAttachAccelerator(opts, listOf(AiBackend.XNNPACK), cores)
            AiBackend.XNNPACK -> tryAttachAccelerator(opts, listOf(AiBackend.XNNPACK), cores)
            AiBackend.CPU -> "CPU (${cores}t)"
        }
        // Per ONNX Runtime docs: avoid ORT CPU threadpool spinning & fighting GPU/XNNPACK
        if (chosen.startsWith("XNNPACK") || chosen.startsWith("WebGPU")) {
            opts.setIntraOpNumThreads(1)
        }
        return opts to chosen
    }

    private fun tryAttachAccelerator(
        opts: OrtSession.SessionOptions,
        order: List<AiBackend>,
        cores: Int,
    ): String {
        for (candidate in order) {
            when (candidate) {
                AiBackend.GPU_FP16, AiBackend.GPU -> {
                    val ok = runCatching {
                        opts.addWebGPU(emptyMap())
                    }.onFailure {
                        Log.w(TAG, "WebGPU (Vulkan) unavailable: ${it.message}")
                    }.isSuccess
                    if (ok) return "WebGPU (Vulkan)"
                }
                AiBackend.XNNPACK -> {
                    val ok = runCatching {
                        opts.addXnnpack(mapOf("intra_op_num_threads" to cores.toString()))
                    }.onFailure {
                        Log.w(TAG, "XNNPACK unavailable: ${it.message}")
                    }.isSuccess
                    if (ok) return "XNNPACK (${cores}t)"
                }
                AiBackend.NNAPI -> {
                    val ok = runCatching {
                        opts.addNnapi(EnumSet.of(NNAPIFlags.USE_FP16, NNAPIFlags.CPU_DISABLED))
                    }.onFailure {
                        Log.w(TAG, "NNAPI (FP16) unavailable: ${it.message}")
                    }.isSuccess
                    if (ok) return "NNAPI (FP16)"
                }
                AiBackend.QNN -> {
                    val ok = runCatching {
                        val method = opts.javaClass.getMethod("addQnn", Map::class.java)
                        method.invoke(opts, mapOf("backend_path" to "libQnnHtp.so"))
                    }.onFailure {
                        Log.w(TAG, "QNN unavailable: ${it.message}")
                    }.isSuccess
                    if (ok) return "QNN (NPU)"
                }
                else -> {}
            }
        }
        return "CPU (${cores}t)"
    }

    // Keep provider options alive for their session, including fallback sessions.
    private val sessionOptions = java.util.IdentityHashMap<OrtSession, OrtSession.SessionOptions>()

    private fun openSession(file: File, options: OrtSession.SessionOptions): OrtSession {
        val tracing = (file.name == ModelSpec.INSWAPPER_128.fileName || file == halfFile) && profiler.start(options)
        return try {
            env.createSession(file.absolutePath, options).also {
                sessionOptions[it] = options
                if (tracing) profiler.attach(it)
            }
        } catch (failure: Throwable) {
            options.close()
            throw failure
        }
    }

    private fun closeSession(session: OrtSession?) {
        if (session == null) return
        profiler.finish(session)
        if (session === swapSession) {
            pinned?.close()
            pinned = null
        }
        runCatching { session.close() }
        runCatching { sessionOptions.remove(session)?.close() }
    }

    private fun createSessionSafe(
        file: File,
        backend: AiBackend,
        dynamicShapes: Boolean = false,
        allowXnnpackFallback: Boolean = true,
    ): Pair<OrtSession, String> {
        Log.i(TAG, "Loading model ${file.name} (${file.length() / 1024} KB), backend=$backend, dynamic=$dynamicShapes")
        val (opts, label) = buildSessionOptions(backend, dynamicShapes)
        return try {
            val s = openSession(file, opts)
            Log.i(TAG, "Loaded ${file.name} with $label")
            s to label
        } catch (t: Throwable) {
            Log.w(TAG, "Failed to load ${file.name} with $label: ${t.message}")
            // If GPU/NNAPI failed on a static model, fall back to XNNPACK before plain CPU
            if (allowXnnpackFallback && !dynamicShapes && !label.startsWith("XNNPACK") && !label.startsWith("CPU")) {
                val (xOpts, xLabel) = buildSessionOptions(AiBackend.XNNPACK, dynamicShapes = false)
                try {
                    val xs = openSession(file, xOpts)
                    Log.i(TAG, "Loaded ${file.name} with $xLabel (fallback)")
                    return xs to "$xLabel (fallback)"
                } catch (xt: Throwable) {
                    Log.w(TAG, "XNNPACK fallback also failed for ${file.name}: ${xt.message}")
                }
            }
            val fallback = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
                setIntraOpNumThreads(activeCpuThreads)
                addConfigEntry("session.intra_op.allow_spinning", "0")
            }
            openSession(file, fallback) to "CPU (fallback)"
        }
    }

    private fun ensureCoreLocked(
        backend: AiBackend,
        needRecognition: Boolean = false,
        needSwap: Boolean = false,
    ) {
        if (loadedBackend != backend && loadedBackend != null) {
            unloadLocked()
        }
        if (detSession == null) {
            val f = modelManager.getModelFile(ModelSpec.DET_500M)
            require(modelManager.isInstalled(ModelSpec.DET_500M)) { "Chybí detekční model det_500m.onnx. Stáhni modely v záložce Modely." }
            detSession = createSessionSafe(f, backend, dynamicShapes = true).first
        }
        if (needRecognition && recSession == null) {
            val f = modelManager.getModelFile(ModelSpec.REC_W600K_R50)
            require(modelManager.isInstalled(ModelSpec.REC_W600K_R50)) { "Chybí rozpoznávací model w600k_r50.onnx. Stáhni modely v záložce Modely." }
            val recBackend = if (backend == AiBackend.GPU_FP16 || backend == AiBackend.GPU) AiBackend.CPU else backend
            val (session, label) = createSessionSafe(f, recBackend, dynamicShapes = false)
            recSession = session
            recognitionOnCpu = label.startsWith("CPU")
        }
        loadedBackend = backend
        if (!needSwap) return
        if (swapSession == null) {
            val f = modelManager.getModelFile(ModelSpec.INSWAPPER_128)
            require(modelManager.isInstalled(ModelSpec.INSWAPPER_128)) { "Chybí swapper model inswapper_128.onnx. Stáhni modely v záložce Modely." }
            val passed = probePrefs.getStringSet("$probeKey:passed", emptySet()).orEmpty()
            val halfSession = if (backend == AiBackend.GPU_FP16 &&
                backend.name in passed && halfFile.length() == Fp16Weights.BYTES
            ) {
                try {
                    val (options, _) = buildSessionOptions(backend, dynamicShapes = false, strict = true)
                    openSession(halfFile, options) to "GPU (Vulkan FP16)"
                } catch (failure: Exception) {
                    Log.w(TAG, "WebGPU FP16 unavailable, keeping the FP32 model", failure)
                    null
                }
            } else null
            val fallback = when {
                backend != AiBackend.GPU_FP16 -> backend
                "GPU" in passed -> AiBackend.GPU
                "XNNPACK" in passed -> AiBackend.XNNPACK
                else -> AiBackend.CPU
            }
            val (s, label) = halfSession ?: createSessionSafe(f, fallback, dynamicShapes = false,
                allowXnnpackFallback = "XNNPACK" in passed)
            swapSession = s
            activeBackendReport = label
        }
        if (emapMatrix == null) {
            emapMatrix = loadEmapMatrix()
        }
    }

    companion object {
        private const val TAG = "KirkifyORT"
    }

    private fun ensureEnhancerLocked(backend: AiBackend): OrtSession? {
        if (enhSession != null) return enhSession
        val f = modelManager.getModelFile(ModelSpec.GFPGAN_1_4_FP16)
        if (!modelManager.isInstalled(ModelSpec.GFPGAN_1_4_FP16)) return null
        // GFPGAN 1.4 FP16 corrupts channels under XNNPACK and collapses to flat mid-grey (0.0 -> 128)
        // under Android WebGPU/Vulkan; always run it on ORT CPU (skipping XNNPACK).
        val (cpuSess, _) = createSessionSafe(
            f,
            AiBackend.CPU,
            dynamicShapes = false,
            allowXnnpackFallback = false,
        )
        enhSession = cpuSess
        return cpuSess
    }

    private fun loadEmapMatrix(): FloatArray {
        val bytes = context.assets.open("models/inswapper_emap.bin").use { it.readBytes() }
        val fb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val arr = FloatArray(fb.remaining())
        fb.get(arr)
        return arr
    }

    /** Create an OnnxTensor matching the session input's expected type (FLOAT or FLOAT16). */
    private fun createTypedTensor(
        session: OrtSession,
        inputName: String,
        data: FloatArray,
        shape: LongArray,
        scratch: DirectFloatInput = imageInput,
    ): OnnxTensor {
        val info = session.inputInfo[inputName]?.info as? TensorInfo
        val javaType = info?.type ?: OnnxJavaType.FLOAT
        return if (javaType == OnnxJavaType.FLOAT16) {
            val halfs = ShortArray(data.size) { FaceMath.floatToHalf(data[it]) }
            OnnxTensor.createTensor(env, ShortBuffer.wrap(halfs), shape, OnnxJavaType.FLOAT16)
        } else {
            OnnxTensor.createTensor(env, scratch.fill(data), shape)
        }
    }

    /** Extract output tensor values as FloatArray regardless of FLOAT or FLOAT16 storage. */
    private fun readOutputAsFloats(tensor: OnnxTensor, reuse: FloatArray? = null): FloatArray {
        val size = tensor.info.numElements.toInt()
        val out = reuse?.takeIf { it.size == size } ?: FloatArray(size)
        if (tensor.info.type == OnnxJavaType.FLOAT16) {
            val sb = tensor.byteBuffer.order(ByteOrder.nativeOrder()).asShortBuffer()
            for (i in out.indices) out[i] = FaceMath.halfToFloat(sb.get())
        } else {
            tensor.floatBuffer.get(out)
        }
        return out
    }

    /** Caller holds the engine mutex. Build reference crops from three local bundled photos. */
    private fun probeCrops(): List<IntArray> {
        val det = modelManager.getModelFile(ModelSpec.DET_500M)
        val temporary = detSession == null
        if (temporary) detSession = createSessionSafe(det, AiBackend.CPU, dynamicShapes = true).first
        try {
            return listOf(0, 5, 7).map { index ->
                val bitmap = context.assets.open("kirks/kirk_$index.jpg").use {
                    checkNotNull(android.graphics.BitmapFactory.decodeStream(it))
                }
                val face = checkNotNull(runScrfdDetect(bitmap, 640, 0.5f, true).maxByOrNull { it.score })
                val matrix = FaceMath.estimateSimilarityMatrix(face.kps, FaceMath.INSWAPPER_128)
                val crop = FaceMath.warpFace(bitmap, matrix, 128, swapCropBmp)
                swapCropBmp = crop
                IntArray(128 * 128).also { crop.getPixels(it, 0, 128, 0, 0, 128, 128) }
            }
        } finally {
            if (temporary) {
                closeSession(detSession)
                detSession = null
            }
        }
    }

    private val halfFile get() = File(context.cacheDir, "inswapper_fp16_${Fp16Weights.HASH.take(8)}.onnx")
    private val legacyHalfFile get() = File(context.cacheDir, "inswapper_fp16.onnx")

    private suspend fun halfCandidate(source: File): File {
        legacyHalfFile.delete()
        val target = halfFile
        if (target.length() == Fp16Weights.BYTES) return target
        check(android.os.StatFs(context.cacheDir.absolutePath).availableBytes > Fp16Weights.BYTES + 64L * 1024 * 1024) {
            "Pro kopii FP16 není dost místa."
        }
        val tmp = File(context.cacheDir, "inswapper_fp16.part")
        val job = currentCoroutineContext()
        try {
            context.assets.open("models/inswapper_fp16.recipe").use { instructions ->
                Fp16Weights.convert(source, instructions, tmp) { job.ensureActive() }
            }
            job.ensureActive()
            check(tmp.renameTo(target))
            return target
        } finally {
            tmp.delete()
        }
    }

    internal suspend fun discardCandidate() = withContext(Dispatchers.IO) {
        mutex.withLock {
            halfFile.delete()
            legacyHalfFile.delete()
            probePrefs.edit().clear().apply()
        }
    }

    private val probePrefs by lazy { context.getSharedPreferences("ort_probe", Context.MODE_PRIVATE) }
    private val probeKey: String
        get() = "${android.os.Build.FINGERPRINT}:${env.version}:${xyz.nexpid.kirkify.BuildConfig.VERSION_CODE}:$activeCpuThreads:${Fp16Weights.HASH.take(8)}"

    private suspend fun probeLocked(
        diagnostics: Boolean,
        onProgress: (BenchmarkState) -> Unit,
    ): BenchmarkState {
        val file = modelManager.getModelFile(ModelSpec.INSWAPPER_128)
        check(modelManager.isInstalled(ModelSpec.INSWAPPER_128)) { "Nejdřív stáhni INSwapper." }
        val crops = probeCrops()
        val latent = FaceMath.l2Normalize(FloatArray(512) { (it % 31 - 15).toFloat() })
        val results = mutableListOf<BackendResult>()
        val refs = Array(3) { IntArray(128 * 128) }
        val available = runCatching { OrtEnvironment.getAvailableProviders() }.getOrNull()
        for ((idx, backend) in BackendBenchmark.candidates.withIndex()) {
            if (backend == AiBackend.NNAPI && !diagnostics) continue
            currentCoroutineContext().ensureActive()
            if (idx > 0) delay(1_200L)
            onProgress(BenchmarkState(backend, results.toList()))
            try {
                val required = when (backend) {
                    AiBackend.GPU_FP16, AiBackend.GPU -> ai.onnxruntime.OrtProvider.WEBGPU
                    AiBackend.NNAPI -> ai.onnxruntime.OrtProvider.NNAPI
                    AiBackend.XNNPACK -> ai.onnxruntime.OrtProvider.XNNPACK
                    else -> ai.onnxruntime.OrtProvider.CPU
                }
                if (available != null && required !in available) error("Nedostupné")
                val candidate = if (backend == AiBackend.GPU_FP16) halfCandidate(file) else file
                val (options, _) = buildSessionOptions(backend, dynamicShapes = false, strict = true)
                swapSession = openSession(candidate, options)
                val times = LongArray(3)
                var minSsim = 1.0
                var minPsnr = Double.POSITIVE_INFINITY
                for (i in -1..2) {
                    currentCoroutineContext().ensureActive()
                    crops[i.coerceAtLeast(0)].copyInto(swapPixels)
                    val start = System.nanoTime()
                    runInswapperLocked(latent)
                    if (i < 0) continue
                    times[i] = System.nanoTime() - start
                    if (backend == AiBackend.CPU) swapOutPx.copyInto(refs[i])
                    val quality = cropQuality(refs[i], swapOutPx)
                    minSsim = minOf(minSsim, quality.ssim)
                    minPsnr = minOf(minPsnr, quality.psnr)
                }
                val sortedTimes = times.sorted()
                val medianNs = sortedTimes[1]
                val spreadNs = (sortedTimes.last() - sortedTimes.first()) / 2L
                val quality = "SSIM %.4f • PSNR %.1f dB".format(minSsim, minPsnr)
                val reason = when {
                    minSsim < 0.96 -> "SSIM pod 0,96"
                    backend != AiBackend.CPU && !profiler.hasProvider(required.name) -> "Akcelerace nepotvrzena"
                    else -> null
                }
                results += BackendResult(backend, medianNs, reason, "$swapNodes • $quality", spreadNs)
            } catch (cancel: CancellationException) {
                throw cancel
            } catch (failure: Exception) {
                Log.w(TAG, "Benchmark failed on $backend", failure)
                if (backend == AiBackend.CPU) error("Referenční test na CPU selhal. Zkontroluj model INSwapper.")
                results += BackendResult(backend, reason = if (failure.message?.contains("dost místa") == true)
                    failure.message else "Nedostupné")
            } finally {
                closeSession(swapSession)
                swapSession = null
            }
        }
        currentCoroutineContext().ensureActive()
        if (results.none { it.backend == AiBackend.GPU_FP16 && it.passed }) halfFile.delete()
        val state = BenchmarkState(results = results)
        val passed = results.filter { it.passed && it.backend != AiBackend.NNAPI }.map { it.backend.name }
        probePrefs.edit().putString(probeKey, state.fastest?.backend?.name ?: "CPU")
            .putStringSet("$probeKey:passed", passed.toSet()).apply()
        onProgress(state)
        return state
    }

    suspend fun benchmark(onProgress: (BenchmarkState) -> Unit) = withContext(Dispatchers.Default) {
        mutex.withLock {
            unloadLocked()
            probeLocked(true, onProgress)
            Unit
        }
    }

    /** Do not select GPU on the basis of provider registration alone. */
    suspend fun videoBackend(requested: AiBackend): AiBackend = withContext(Dispatchers.Default) {
        if (requested == AiBackend.CPU) return@withContext requested
        mutex.withLock {
            if (!probePrefs.contains(probeKey)) {
                unloadLocked()
                // If a native driver terminates the process, restart conservatively.
                @Suppress("ApplySharedPref") // Must persist before invoking a native driver.
                val recorded = probePrefs.edit().putString(probeKey, "CPU").commit()
                if (!recorded) return@withLock AiBackend.CPU
                try {
                    probeLocked(false) { state ->
                        state.running?.let { activeBackendReport = "Ověřuji ${it.label}" }
                    }
                } catch (cancel: CancellationException) {
                    probePrefs.edit().remove(probeKey).apply()
                    throw cancel
                } catch (failure: Exception) {
                    Log.w(TAG, "Use CPU after failed device check", failure)
                } finally {
                    activeBackendReport = "Nenahráno"
                }
            }
            val passed = probePrefs.getStringSet("$probeKey:passed", emptySet()).orEmpty()
            if (requested.name in passed) requested
            else AiBackend.valueOf(probePrefs.getString(probeKey, "CPU") ?: "CPU")
        }
    }

    /** Pre-load required ONNX sessions ahead of time (e.g. before video FPS/ETA timer starts). */
    suspend fun warmUp(
        backend: AiBackend = AiBackend.AUTO,
        needRecognition: Boolean = false,
        useEnhancer: Boolean = false,
    ) = withContext(Dispatchers.Default) {
        mutex.withLock {
            ensureCoreLocked(backend, needRecognition = needRecognition, needSwap = true)
            if (useEnhancer) {
                ensureEnhancerLocked(backend)
            }
        }
    }

    /** Identify only the selected targets when the user requests selective video export. */
    suspend fun identifyTargets(bitmap: Bitmap, faces: List<DetectedFace>, backend: AiBackend): List<FloatArray> =
        withContext(Dispatchers.Default) {
            mutex.withLock {
                if (faces.isEmpty()) return@withLock emptyList()
                ensureCoreLocked(backend, needRecognition = true)
                faces.map { computeEmbeddingLocked(bitmap, it.kps) }
            }
        }

    /** Source photos need identities. Target overlays only need coordinates and thumbnails. */
    suspend fun detectFaces(
        bitmap: Bitmap,
        detSize: Int = 640,
        detThresh: Float = 0.50f,
        backend: AiBackend = AiBackend.AUTO,
        includeThumbnails: Boolean = true,
        identify: Boolean = true,
    ): List<DetectedFace> = withContext(Dispatchers.Default) {
        mutex.withLock {
            ensureCoreLocked(backend)
            var faces = runScrfdDetect(bitmap, detSize, detThresh)
            // Automatic fallback to standard 640px if non-standard detSize missed all faces
            if (faces.isEmpty() && detSize != 640) {
                faces = runScrfdDetect(bitmap, 640, detThresh)
            }
            if (identify && faces.isNotEmpty()) ensureCoreLocked(backend, needRecognition = true)
            val w = bitmap.width.coerceAtLeast(1).toFloat()
            val h = bitmap.height.coerceAtLeast(1).toFloat()
            faces.sortedBy { it.bbox[0] }.mapIndexed { idx, raw ->
                val emb = if (identify) computeEmbeddingLocked(bitmap, raw.kps) else null
                val thumb = if (includeThumbnails) FaceMath.cropThumbnail(bitmap, raw.bbox, 112) else null
                DetectedFace(
                    index = idx,
                    bbox = raw.bbox,
                    bboxNorm = floatArrayOf(
                        (raw.bbox[0] / w).coerceIn(0f, 1f),
                        (raw.bbox[1] / h).coerceIn(0f, 1f),
                        (raw.bbox[2] / w).coerceIn(0f, 1f),
                        (raw.bbox[3] / h).coerceIn(0f, 1f),
                    ),
                    kps = raw.kps,
                    score = raw.score,
                    embedding = emb,
                    thumbnail = thumb,
                )
            }
        }
    }

    /** Swap selected faces in [bitmap] with [sourceEmbedding] and optional GFPGAN HD enhancement. */
    internal suspend fun swapFaces(
        bitmap: Bitmap,
        sourceEmbedding: FloatArray,
        options: SwapOptions,
        backend: AiBackend = AiBackend.AUTO,
        mutateInPlace: Boolean = false,
        video: FrameSample? = null,
        knownFaces: List<DetectedFace>? = null,
    ): Pair<Bitmap, Int> = withContext(Dispatchers.Default) {
        mutex.withLock {
            val needRec = !options.swapAllFaces && options.targetEmbeddings.isNotEmpty()
            ensureCoreLocked(backend, needRecognition = needRec)
            var rawFaces = knownFaces?.map { RawFace(it.bbox, it.kps, it.score) }
                ?: runScrfdDetect(bitmap, options.detSize, options.detThresh, video != null, video)
            // Only retry stills without an existing detection result.
            if (knownFaces == null && rawFaces.isEmpty() && options.detSize != 640 && video == null) {
                rawFaces = runScrfdDetect(bitmap, 640, options.detThresh)
            }
            val tDet = System.nanoTime()
            if (rawFaces.isEmpty()) return@withLock bitmap to 0
            rawFaces = rawFaces.sortedBy { it.bbox[0] }

            val chosen = when {
                needRec -> {
                    rawFaces.filter { raw ->
                        val emb = computeEmbeddingLocked(bitmap, raw.kps)
                        options.targetEmbeddings.maxOfOrNull { ref -> FaceMath.cosineSimilarity(emb, ref) }
                            ?.let { it >= options.similarityThresh } ?: false
                    }
                }
                !options.swapAllFaces -> {
                    rawFaces.filterIndexed { idx, _ -> idx in options.selectedFaceIndices }
                }
                else -> rawFaces
            }
            if (needRec) video?.since(Stage.IDENTIFY, tDet)
            if (chosen.isEmpty()) {
                return@withLock bitmap to 0
            }

            ensureCoreLocked(backend, needSwap = true)
            val latent = projectLatentLocked(sourceEmbedding)
            var enhancer = if (options.useEnhancer && options.enhancerBlend > 0f) {
                ensureEnhancerLocked(backend)
            } else null

            var working = if (mutateInPlace && bitmap.isMutable && bitmap.config == Bitmap.Config.ARGB_8888) {
                bitmap
            } else {
                bitmap.copy(Bitmap.Config.ARGB_8888, true)
            }
            for (face in chosen) {
                val ts0 = System.nanoTime()
                val swapMat = FaceMath.estimateSimilarityMatrix(face.kps, FaceMath.INSWAPPER_128)
                val crop128 = FaceMath.warpFace(working, swapMat, 128, reuseBitmap = swapCropBmp)
                swapCropBmp = crop128
                crop128.getPixels(swapPixels, 0, 128, 0, 0, 128, 128)
                video?.since(Stage.ALIGN, ts0)
                runInswapperWithFallbackLocked(latent, video)
                val blendStart = System.nanoTime()
                if (options.colorMatch) {
                    FaceMath.matchCropColor(swapOutPx, swapPixels, 128, strength = 0.45f)
                }
                working = FaceMath.pasteBackSoft(working, swapOutPx, 128, pasteBuffer, swapMat, options.maskFeather)
                video?.since(Stage.BLEND, blendStart)

                if (enhancer != null) {
                    val te0 = System.nanoTime()
                    val enhMat = FaceMath.estimateSimilarityMatrix(face.kps, FaceMath.FFHQ_512)
                    val crop512 = FaceMath.warpFace(working, enhMat, 512, reuseBitmap = enhCropBmp)
                    enhCropBmp = crop512
                    val restored = runEnhancerWithFallbackLocked(enhancer, crop512, options.enhancerBlend)
                    enhancer = enhSession
                    if (restored != null) {
                        working = FaceMath.pasteBackSoft(working, restored, 512, pasteBuffer, enhMat, options.maskFeather)
                    }
                    video?.since(Stage.ENHANCE, te0)
                }
            }
            working to chosen.size
        }
    }

    private data class RawFace(val bbox: FloatArray, val kps: Array<FloatArray>, val score: Float)

    private fun runScrfdDetect(
        bitmap: Bitmap,
        detSize: Int,
        thresh: Float,
        trimPadding: Boolean = false,
        video: FrameSample? = null,
    ): List<RawFace> {
        val prepStart = System.nanoTime()
        val session = detSession ?: return emptyList()
        val (newW, newH, inputW, inputH) = detectorSize(bitmap.width, bitmap.height, detSize, trimPadding)
        val scaleX = newW.toFloat() / bitmap.width
        val scaleY = newH.toFloat() / bitmap.height

        val canvasBmp = detCanvasBmp?.takeIf { it.width == inputW && it.height == inputH }
            ?: createBitmap(inputW, inputH).also { detCanvasBmp = it }
        val canvas = Canvas(canvasBmp)
        canvas.drawColor(Color.BLACK)
        canvas.drawBitmap(bitmap, null, Rect(0, 0, newW, newH), filterPaint)

        val hw = inputW * inputH
        if (detPixels.size < hw) detPixels = IntArray(hw)
        val pixels = detPixels
        canvasBmp.getPixels(pixels, 0, inputW, 0, 0, inputW, inputH)
        if (detInputData.size != 3 * hw) detInputData = FloatArray(3 * hw)
        val inputData = detInputData
        val inv128 = 1f / 128f
        for (i in 0 until hw) {
            val p = pixels[i]
            inputData[i] = (((p shr 16) and 0xFF) - 127.5f) * inv128
            inputData[hw + i] = (((p shr 8) and 0xFF) - 127.5f) * inv128
            inputData[2 * hw + i] = ((p and 0xFF) - 127.5f) * inv128
        }

        val inputName = session.inputNames.first()
        val shape = longArrayOf(1, 3, inputH.toLong(), inputW.toLong())
        val candidates = mutableListOf<RawFace>()
        val strides = intArrayOf(8, 16, 32)
        val fmc = strides.size
        val numAnchors = 2

        val tensor = createTypedTensor(session, inputName, inputData, shape)
        val detectStart = System.nanoTime()
        video?.add(Stage.CONVERT, detectStart - prepStart)
        tensor.use {
            session.run(mapOf(inputName to tensor)).use { results ->
                check(results.size() >= fmc * 3) { "Neplatný výstup detektoru." }
                fun read(index: Int): FloatArray {
                    val out = readOutputAsFloats(results[index] as OnnxTensor, detOutputs[index])
                    detOutputs[index] = out
                    return out
                }

                for (sIdx in 0 until fmc) {
                    val stride = strides[sIdx]
                    val scores = read(sIdx)
                    // Most levels have no detections. Avoid copying 14 floats per anchor from JNI there.
                    if (scores.none { it.isFinite() && it >= thresh }) continue
                    val boxes = read(sIdx + fmc)
                    val kpss = read(sIdx + fmc * 2)

                    val featH = inputH / stride
                    val featW = inputW / stride
                    val total = featH * featW * numAnchors
                    if (scores.size < total || boxes.size < 4 * total || kpss.size < 10 * total) continue

                    for (y in 0 until featH) {
                        for (x in 0 until featW) {
                            val ax = x * stride.toFloat()
                            val ay = y * stride.toFloat()
                            for (a in 0 until numAnchors) {
                                val row = (y * featW + x) * numAnchors + a
                                val sc = scores[row]
                                if (!sc.isFinite() || sc < thresh) continue

                                val bOff = row * 4
                                val x1 = (ax - boxes[bOff] * stride) / scaleX
                                val y1 = (ay - boxes[bOff + 1] * stride) / scaleY
                                val x2 = (ax + boxes[bOff + 2] * stride) / scaleX
                                val y2 = (ay + boxes[bOff + 3] * stride) / scaleY

                                val kOff = row * 10
                                val kps = Array(5) { k ->
                                    floatArrayOf(
                                        (ax + kpss[kOff + k * 2] * stride) / scaleX,
                                        (ay + kpss[kOff + k * 2 + 1] * stride) / scaleY,
                                    )
                                }
                                candidates.add(RawFace(floatArrayOf(x1, y1, x2, y2), kps, sc))
                            }
                        }
                    }
                }
            }
        }
        return nms(candidates, 0.4f).also { video?.since(Stage.DETECT, detectStart) }
    }

    private fun nms(faces: List<RawFace>, iouThresh: Float): List<RawFace> {
        val sorted = faces.sortedByDescending { it.score }
        val keep = mutableListOf<RawFace>()
        val suppressed = BooleanArray(sorted.size)
        for (i in sorted.indices) {
            if (suppressed[i]) continue
            val a = sorted[i]
            keep.add(a)
            for (j in i + 1 until sorted.size) {
                if (suppressed[j]) continue
                if (iou(a.bbox, sorted[j].bbox) > iouThresh) {
                    suppressed[j] = true
                }
            }
        }
        return keep
    }

    private fun iou(a: FloatArray, b: FloatArray): Float {
        val xx1 = max(a[0], b[0])
        val yy1 = max(a[1], b[1])
        val xx2 = min(a[2], b[2])
        val yy2 = min(a[3], b[3])
        val inter = max(0f, xx2 - xx1) * max(0f, yy2 - yy1)
        val areaA = max(0f, a[2] - a[0]) * max(0f, a[3] - a[1])
        val areaB = max(0f, b[2] - b[0]) * max(0f, b[3] - b[1])
        val union = areaA + areaB - inter
        return if (union <= 1e-6f) 0f else inter / union
    }

    private fun computeEmbeddingLocked(bitmap: Bitmap, kps: Array<FloatArray>): FloatArray {
        val session = checkNotNull(recSession)
        val mat = FaceMath.estimateSimilarityMatrix(kps, FaceMath.ARCFACE_112)
        val crop = FaceMath.warpFace(bitmap, mat, 112, reuseBitmap = recCropBmp)
        recCropBmp = crop
        val pixels = recPixels
        crop.getPixels(pixels, 0, 112, 0, 0, 112, 112)
        val hw = 112 * 112
        val data = recBlob
        for (i in 0 until hw) {
            val p = pixels[i]
            data[i] = (((p shr 16) and 0xFF) - 127.5f) / 127.5f
            data[hw + i] = (((p shr 8) and 0xFF) - 127.5f) / 127.5f
            data[2 * hw + i] = ((p and 0xFF) - 127.5f) / 127.5f
        }
        return try {
            readEmbedding(session, data)
        } catch (e: Exception) {
            if (recognitionOnCpu) throw e
            Log.w(TAG, "ArcFace inference failed, switching to CPU", e)
            closeSession(session)
            recSession = null
            val file = modelManager.getModelFile(ModelSpec.REC_W600K_R50)
            val cpu = createSessionSafe(file, AiBackend.CPU).first
            recSession = cpu
            recognitionOnCpu = true
            readEmbedding(cpu, data)
        }
    }

    private fun readEmbedding(session: OrtSession, data: FloatArray): FloatArray {
        val inputName = session.inputNames.first()
        createTypedTensor(session, inputName, data, longArrayOf(1, 3, 112, 112)).use { t ->
            session.run(mapOf(inputName to t)).use { res ->
                val raw = readOutputAsFloats(res[0] as OnnxTensor)
                check(raw.size == 512 && raw.all { it.isFinite() } && raw.any { kotlin.math.abs(it) > 1e-6f }) {
                    "Model ArcFace vrátil neplatnou identitu."
                }
                return FaceMath.l2Normalize(raw)
            }
        }
    }

    private fun projectLatentLocked(normedEmb: FloatArray): FloatArray {
        val prevSrc = cachedLatentSource
        val prevRes = cachedLatentResult
        if (prevSrc != null && prevRes != null && prevSrc.contentEquals(normedEmb)) {
            return prevRes
        }
        val emap = emapMatrix ?: return normedEmb
        val emb = FaceMath.l2Normalize(normedEmb)
        val out = FloatArray(512)
        for (j in 0 until 512) {
            var sum = 0f
            for (i in 0 until 512) {
                sum += emb[i] * emap[i * 512 + j]
            }
            out[j] = sum
        }
        val result = FaceMath.l2Normalize(out)
        cachedLatentSource = normedEmb.copyOf()
        cachedLatentResult = result
        return result
    }

    private fun runInswapperWithFallbackLocked(latent512: FloatArray, video: FrameSample?) {
        while (true) {
            try {
                return runInswapperLocked(latent512, video)
            } catch (failure: Exception) {
                if (activeBackendReport.startsWith("CPU")) throw failure
                val passed = probePrefs.getStringSet("$probeKey:passed", emptySet()).orEmpty()
                val next = if (!activeBackendReport.startsWith("XNNPACK") && "XNNPACK" in passed) {
                    AiBackend.XNNPACK
                } else AiBackend.CPU
                Log.w(TAG, "INSwapper failed on $activeBackendReport, trying $next", failure)
                closeSession(swapSession)
                swapSession = null
                val file = modelManager.getModelFile(ModelSpec.INSWAPPER_128)
                val (session, label) = createSessionSafe(file, next)
                swapSession = session
                activeBackendReport = "$label (fallback)"
            }
        }
    }

    private fun runInswapperLocked(latent512: FloatArray, video: FrameSample? = null) {
        val prepare = System.nanoTime()
        val session = checkNotNull(swapSession)
        val size = 128
        val hw = size * size
        val inv255 = 1f / 255f
        for (i in 0 until hw) {
            val p = swapPixels[i]
            swapBlob[i] = ((p shr 16) and 0xFF) * inv255
            swapBlob[hw + i] = ((p shr 8) and 0xFF) * inv255
            swapBlob[2 * hw + i] = (p and 0xFF) * inv255
        }

        val buffers = pinned ?: SwapBuffers(env).also { pinned = it }
        buffers.prepare(swapBlob, latent512)
        val start = System.nanoTime()
        video?.add(Stage.ALIGN, start - prepare)
        try {
            buffers.infer(session)
        } finally {
            video?.since(Stage.SWAP, start)
        }
        val outputStart = System.nanoTime()
        buffers.read(swapBlob)
        var high = 0
        for (i in 0 until hw) {
            val rv = swapBlob[i]
            val gv = swapBlob[hw + i]
            val bv = swapBlob[2 * hw + i]
            check(rv.isFinite() && gv.isFinite() && bv.isFinite()) { "INSwapper returned NaN/Inf" }
            val r = FaceMath.toByteChannel(rv * 255f)
            val g = FaceMath.toByteChannel(gv * 255f)
            val b = FaceMath.toByteChannel(bv * 255f)
            high = maxOf(high, maxOf(r, g, b))
            swapOutPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        check(high > 1) { "INSwapper returned a black image" }
        video?.since(Stage.OUTPUT, outputStart)
        profiler.finish(session)
    }

    private fun runEnhancerWithFallbackLocked(session: OrtSession, crop512: Bitmap, blend: Float): IntArray? {
        val result = runCatching { runEnhancerLocked(session, crop512, blend) }
        result.getOrNull()?.let { return it }

        val err = result.exceptionOrNull()
        Log.w(TAG, "gfpgan failed (${err?.message}), reloading enhancer on CPU")
        closeSession(enhSession)
        enhSession = null
        val f = modelManager.getModelFile(ModelSpec.GFPGAN_1_4_FP16)
        val (cpuSess, _) = createSessionSafe(f, AiBackend.CPU, dynamicShapes = false, allowXnnpackFallback = false)
        enhSession = cpuSess
        return runEnhancerLocked(cpuSess, crop512, blend)
    }

    private fun runEnhancerLocked(session: OrtSession, crop512: Bitmap, blend: Float): IntArray {
        val size = 512
        val hw = size * size
        val pixels = enhPixels ?: IntArray(hw).also { enhPixels = it }
        val outPx = enhOutPx ?: IntArray(hw).also { enhOutPx = it }
        crop512.getPixels(pixels, 0, size, 0, 0, size, size)

        val inputName = session.inputNames.first()
        val inType = (session.inputInfo[inputName]?.info as? TensorInfo)?.type ?: OnnxJavaType.FLOAT
        val inv1275 = 1f / 127.5f

        val tensor = if (inType == OnnxJavaType.FLOAT16) {
            val halfs = enhHalfBlob ?: ShortArray(3 * hw).also { enhHalfBlob = it }
            val table = EnhancerChannels.input
            for (i in 0 until hw) {
                val p = pixels[i]
                halfs[i] = table[(p shr 16) and 255]
                halfs[hw + i] = table[(p shr 8) and 255]
                halfs[2 * hw + i] = table[p and 255]
            }
            val buffer = enhHalfInput ?: ByteBuffer.allocateDirect(halfs.size * 2)
                .order(ByteOrder.nativeOrder()).asShortBuffer().also { enhHalfInput = it }
            buffer.clear()
            buffer.put(halfs)
            buffer.flip()
            OnnxTensor.createTensor(env, buffer, longArrayOf(1, 3, 512, 512), OnnxJavaType.FLOAT16)
        } else {
            val blob = enhFloatBlob ?: FloatArray(3 * hw).also { enhFloatBlob = it }
            for (i in 0 until hw) {
                val p = pixels[i]
                blob[i] = ((p shr 16) and 0xFF) * inv1275 - 1f
                blob[hw + i] = ((p shr 8) and 0xFF) * inv1275 - 1f
                blob[2 * hw + i] = (p and 0xFF) * inv1275 - 1f
            }
            OnnxTensor.createTensor(env, imageInput.fill(blob), longArrayOf(1, 3, 512, 512))
        }

        tensor.use { t ->
            session.run(mapOf(inputName to t)).use { res ->
                val outTensor = res[0] as OnnxTensor
                var nanCount = 0
                if (outTensor.info.type == OnnxJavaType.FLOAT16) {
                    val outHalfs = enhHalfBlob ?: ShortArray(3 * hw).also { enhHalfBlob = it }
                    val sb = outTensor.byteBuffer.order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                    sb.get(outHalfs, 0, 3 * hw)
                    nanCount = EnhancerChannels.unpack(outHalfs, outPx)
                    if (nanCount > 0) {
                        throw IllegalStateException("gfpgan FP16 output corrupted ($nanCount/$hw pixels)")
                    }
                } else {
                    val outFloats = enhFloatBlob ?: FloatArray(3 * hw).also { enhFloatBlob = it }
                    outTensor.floatBuffer.get(outFloats, 0, 3 * hw)
                    for (i in 0 until hw) {
                        val rv = outFloats[i]
                        val gv = outFloats[hw + i]
                        val bv = outFloats[2 * hw + i]
                        if (!rv.isFinite() || !gv.isFinite() || !bv.isFinite()) nanCount++
                        val r = FaceMath.toByteChannel((rv.coerceIn(-1f, 1f) + 1f) * 127.5f)
                        val g = FaceMath.toByteChannel((gv.coerceIn(-1f, 1f) + 1f) * 127.5f)
                        val b = FaceMath.toByteChannel((bv.coerceIn(-1f, 1f) + 1f) * 127.5f)
                        outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                    }
                    if (nanCount > 0) {
                        throw IllegalStateException("gfpgan FP32 output corrupted ($nanCount/$hw pixels)")
                    }
                }
                var minCh = 255
                var maxCh = 0
                for (i in 0 until hw step 16) {
                    val p = outPx[i]
                    val r = (p shr 16) and 0xFF
                    val g = (p shr 8) and 0xFF
                    val b = p and 0xFF
                    minCh = minOf(minCh, r, g, b)
                    maxCh = maxOf(maxCh, r, g, b)
                }
                if (maxCh - minCh < 8) {
                    throw IllegalStateException("gfpgan output collapsed/flat ($minCh..$maxCh)")
                }
            }
        }
        FaceMath.blendPixels(outPx, pixels, blend)
        return if (blend >= 0.92f) {
            FaceMath.sharpenCrop(outPx, pixels, size, size, 0.24f)
            pixels
        } else outPx
    }
}
