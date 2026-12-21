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
    private val latentInput = DirectFloatInput()
    private val filterPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private var detCanvasBmp: Bitmap? = null
    private val detOutputs = arrayOfNulls<FloatArray>(9)
    private var detPixels: IntArray = IntArray(0)
    private var detInputData: FloatArray = FloatArray(0)
    private var recCropBmp: Bitmap? = null
    private val recPixels = IntArray(112 * 112)
    private val recBlob = FloatArray(3 * 112 * 112)
    private var swapCropBmp: Bitmap? = null
    private var swapOutBmp: Bitmap? = null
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
    private var frameLogCounter = 0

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
        val cores = Runtime.getRuntime().availableProcessors().coerceIn(1, 4)
        opts.setIntraOpNumThreads(cores)
        opts.setInterOpNumThreads(1)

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
            AiBackend.AUTO -> tryAttachAccelerator(opts, listOf(AiBackend.GPU, AiBackend.NNAPI, AiBackend.XNNPACK), cores)
            AiBackend.GPU -> tryAttachAccelerator(opts, listOf(AiBackend.GPU, AiBackend.NNAPI, AiBackend.XNNPACK), cores)
            AiBackend.QNN -> tryAttachAccelerator(opts, listOf(AiBackend.QNN, AiBackend.GPU, AiBackend.NNAPI, AiBackend.XNNPACK), cores)
            AiBackend.NNAPI -> tryAttachAccelerator(opts, listOf(AiBackend.NNAPI, AiBackend.GPU, AiBackend.XNNPACK), cores)
            AiBackend.XNNPACK -> tryAttachAccelerator(opts, listOf(AiBackend.XNNPACK), cores)
            AiBackend.CPU -> "CPU (${cores}t)"
        }
        // Per ONNX Runtime docs: avoid ORT CPU threadpool spinning & fighting GPU/XNNPACK
        if (chosen.startsWith("XNNPACK") || chosen.startsWith("WebGPU")) {
            opts.setIntraOpNumThreads(1)
            runCatching { opts.addConfigEntry("session.intra_op.allow_spinning", "0") }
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
                AiBackend.GPU -> {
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
                        opts.addNnapi(EnumSet.of(NNAPIFlags.USE_FP16))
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
        return try {
            env.createSession(file.absolutePath, options).also { sessionOptions[it] = options }
        } catch (failure: Throwable) {
            options.close()
            throw failure
        }
    }

    private fun closeSession(session: OrtSession?) {
        if (session == null) return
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
                setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(1, 4))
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
            val (session, label) = createSessionSafe(f, backend, dynamicShapes = false)
            recSession = session
            recognitionOnCpu = label.startsWith("CPU")
        }
        loadedBackend = backend
        if (!needSwap) return
        if (swapSession == null) {
            val f = modelManager.getModelFile(ModelSpec.INSWAPPER_128)
            require(modelManager.isInstalled(ModelSpec.INSWAPPER_128)) { "Chybí swapper model inswapper_128.onnx. Stáhni modely v záložce Modely." }
            val (s, label) = createSessionSafe(f, backend, dynamicShapes = false)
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
        // GFPGAN 1.4 FP16 corrupts output channels under XNNPACK on ARM64;
        // try WebGPU/NNAPI when selected (or AUTO), otherwise fall back directly to CPU (skipping XNNPACK).
        val enhBackend = when (backend) {
            AiBackend.XNNPACK -> AiBackend.CPU
            else -> backend
        }
        val (s, label) = createSessionSafe(
            f,
            enhBackend,
            dynamicShapes = false,
            allowXnnpackFallback = false,
        )
        // If AUTO fell through to XNNPACK inside tryAttachAccelerator, reload on CPU instead
        if (label.startsWith("XNNPACK")) {
            closeSession(s)
            val (cpuSess, _) = createSessionSafe(f, AiBackend.CPU, dynamicShapes = false, allowXnnpackFallback = false)
            enhSession = cpuSess
            return cpuSess
        }
        enhSession = s
        return s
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

    /** Only one large session lives at a time. Never time a fallback as the requested provider. */
    suspend fun benchmark(onProgress: (BenchmarkState) -> Unit) = withContext(Dispatchers.Default) {
        mutex.withLock {
            val file = modelManager.getModelFile(ModelSpec.INSWAPPER_128)
            check(modelManager.isInstalled(ModelSpec.INSWAPPER_128)) { "Nejdřív stáhni INSwapper." }
            unloadLocked()
            BackendBenchmark.fillTestPattern(swapPixels)
            val latent = FaceMath.l2Normalize(FloatArray(512) { (it % 31 - 15).toFloat() })
            val results = mutableListOf<BackendResult>()
            var reference: IntArray? = null
            for (backend in BackendBenchmark.candidates) {
                currentCoroutineContext().ensureActive()
                onProgress(BenchmarkState(backend, results.toList()))
                try {
                    val (options, _) = buildSessionOptions(backend, dynamicShapes = false, strict = true)
                    swapSession = openSession(file, options)
                    val times = LongArray(3)
                    for (i in -1..2) {
                        currentCoroutineContext().ensureActive()
                        val start = System.nanoTime()
                        runInswapperLocked(latent)
                        if (i >= 0) times[i] = System.nanoTime() - start
                        if (reference == null) reference = swapOutPx.copyOf()
                        check(BackendBenchmark.agrees(reference, swapOutPx)) { "Odlišný výstup" }
                    }
                    results += BackendResult(backend, times.sorted()[1])
                } catch (cancel: CancellationException) {
                    throw cancel
                } catch (failure: Exception) {
                    Log.w(TAG, "Benchmark failed on $backend", failure)
                    if (backend == AiBackend.CPU) error("Referenční test na CPU selhal. Zkontroluj model INSwapper.")
                    val reason = if (failure.message == "Odlišný výstup") "Odlišný výstup" else "Nedostupné"
                    results += BackendResult(backend, reason = reason)
                } finally {
                    closeSession(swapSession)
                    swapSession = null
                }
            }
            currentCoroutineContext().ensureActive()
            onProgress(BenchmarkState(results = results))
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
        turbo: Boolean = false,
    ): List<DetectedFace> = withContext(Dispatchers.Default) {
        mutex.withLock {
            ensureCoreLocked(backend)
            var faces = runScrfdDetect(bitmap, detSize, detThresh, trimPadding = turbo)
            // Automatic fallback to standard 640px if non-standard detSize missed all faces
            if (!turbo && faces.isEmpty() && detSize != 640) {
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
        video: VideoInference? = null,
        ptsUs: Long = 0L,
        knownFaces: List<DetectedFace>? = null,
    ): Pair<Bitmap, Int> = withContext(Dispatchers.Default) {
        mutex.withLock {
            val needRec = !options.swapAllFaces && options.targetEmbeddings.isNotEmpty()
            ensureCoreLocked(backend, needRecognition = needRec)
            val t0 = System.nanoTime()
            var rawFaces = knownFaces?.map { RawFace(it.bbox, it.kps, it.score) }
                ?: runScrfdDetect(bitmap, options.detSize, options.detThresh, video != null || options.turboVideo)
            // Only retry stills without an existing detection result.
            if (knownFaces == null && rawFaces.isEmpty() && options.detSize != 640 && !options.turboVideo && video == null) {
                rawFaces = runScrfdDetect(bitmap, 640, options.detThresh)
            }
            val tDet = System.nanoTime()
            if (video != null) video.detectNs += tDet - t0
            // Do not carry results across cuts, missing faces, or multiple candidates.
            val cache = video?.cache
            if (rawFaces.size != 1) cache?.clear()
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
            if (needRec && video != null) video.identifyNs += System.nanoTime() - tDet
            if (chosen.isEmpty()) {
                cache?.clear()
                return@withLock bitmap to 0
            }
            val singleFaceCache = cache?.takeIf { rawFaces.size == 1 }

            ensureCoreLocked(backend, needSwap = true)
            val latent = projectLatentLocked(sourceEmbedding)
            var enhancer = if (options.useEnhancer && options.enhancerBlend > 0.01f) {
                ensureEnhancerLocked(backend)
            } else null

            var working = if (mutateInPlace && bitmap.isMutable && bitmap.config == Bitmap.Config.ARGB_8888) {
                bitmap
            } else {
                bitmap.copy(Bitmap.Config.ARGB_8888, true)
            }
            var swapNs = 0L
            var enhNs = 0L
            for (face in chosen) {
                val ts0 = System.nanoTime()
                val swapMat = FaceMath.estimateSimilarityMatrix(face.kps, FaceMath.INSWAPPER_128)
                val crop128 = FaceMath.warpFace(working, swapMat, 128, reuseBitmap = swapCropBmp)
                swapCropBmp = crop128
                crop128.getPixels(swapPixels, 0, 128, 0, 0, 128, 128)
                val cached = singleFaceCache?.lookup(ptsUs, face.bbox, swapPixels)
                if (cached != null) {
                    video.reused++
                    cached.copyInto(swapOutPx)
                } else {
                    runInswapperWithFallbackLocked(latent)
                    singleFaceCache?.save(ptsUs, face.bbox, swapPixels, swapOutPx)
                }
                if (options.colorMatch) {
                    FaceMath.matchCropColor(swapOutPx, swapPixels, 128, strength = 0.45f)
                }
                if (options.turboVideo) {
                    val swapped128 = swapOutBmp
                        ?: createBitmap(128, 128).also { swapOutBmp = it }
                    FaceMath.pasteVideoCrop(working, swapped128, swapOutPx, swapMat, options.maskFeather)
                } else {
                    working = FaceMath.pasteBackSoft(working, swapOutPx, 128, pasteBuffer, swapMat, options.maskFeather)
                }
                swapNs += System.nanoTime() - ts0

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
                    enhNs += System.nanoTime() - te0
                }
            }
            if (video != null) {
                video.swapNs += swapNs
                video.enhanceNs += enhNs
            }
            val n = frameLogCounter++
            if (n < 3 || n % 30 == 0) {
                Log.i(
                    TAG,
                    "Frame #$n (${chosen.size} face, $activeBackendReport): det=${(tDet - t0) / 1_000_000}ms swap=${swapNs / 1_000_000}ms enh=${enhNs / 1_000_000}ms",
                )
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
    ): List<RawFace> {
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

        createTypedTensor(session, inputName, inputData, shape).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { results ->
                if (results.size() < fmc * 3) return emptyList()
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
        return nms(candidates, 0.4f)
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

    private fun runInswapperWithFallbackLocked(latent512: FloatArray) {
        while (true) {
            try {
                return runInswapperLocked(latent512)
            } catch (failure: Exception) {
                if (activeBackendReport.startsWith("CPU")) throw failure
                val next = if (activeBackendReport.startsWith("XNNPACK")) AiBackend.CPU else AiBackend.XNNPACK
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

    private fun runInswapperLocked(latent512: FloatArray) {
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

        val inputNames = session.inputNames.toList()
        val targetName = inputNames.firstOrNull { it.contains("target", ignoreCase = true) } ?: inputNames[0]
        val sourceName = inputNames.firstOrNull { it.contains("source", ignoreCase = true) } ?: inputNames[1]

        createTypedTensor(session, targetName, swapBlob, longArrayOf(1, 3, 128, 128)).use { tTarget ->
            createTypedTensor(session, sourceName, latent512, longArrayOf(1, 512), latentInput).use { tSource ->
                session.run(mapOf(targetName to tTarget, sourceName to tSource)).use { res ->
                    val outTensor = res[0] as OnnxTensor
                    // The input was copied to a direct buffer, and inference has completed.
                    val out = readOutputAsFloats(outTensor, swapBlob)
                    var nanCount = 0
                    for (i in 0 until hw) {
                        val rv = out[i]
                        val gv = out[hw + i]
                        val bv = out[2 * hw + i]
                        if (!rv.isFinite() || !gv.isFinite() || !bv.isFinite()) nanCount++
                        val r = FaceMath.toByteChannel(rv * 255f)
                        val g = FaceMath.toByteChannel(gv * 255f)
                        val b = FaceMath.toByteChannel(bv * 255f)
                        swapOutPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                    }
                    if (nanCount > 0) {
                        throw IllegalStateException("inswapper output corrupted ($nanCount/$hw NaN pixels)")
                    }
                }
            }
        }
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
        return runCatching { runEnhancerLocked(cpuSess, crop512, blend) }.getOrNull()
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
                    if (nanCount > hw / 10) {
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
                    if (nanCount > hw / 10) {
                        throw IllegalStateException("gfpgan FP32 output corrupted ($nanCount/$hw pixels)")
                    }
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
