package xyz.nexpid.kirkify.engine

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.util.Log
import xyz.nexpid.kirkify.data.ModelManager
import xyz.nexpid.kirkify.data.ModelSpec
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.ShortBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Pure-Kotlin ONNX Runtime face detection (SCRFD det_500m), recognition (w600k_mbf),
 * swapping (inswapper_128_fp16), and HD enhancement (gfpgan_1.4_fp16).
 */
class OnnxFaceEngine(
    private val context: Context,
    private val modelManager: ModelManager,
) {
    private val mutex = Mutex()
    private val env: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }

    private var detSession: OrtSession? = null
    private var recSession: OrtSession? = null
    private var swapSession: OrtSession? = null
    private var enhSession: OrtSession? = null
    private var loadedBackend: AiBackend? = null
    private var emapMatrix: FloatArray? = null

    var activeBackendReport: String = "Nenahráno"
        private set

    fun unload() {
        runCatching { detSession?.close() }
        runCatching { recSession?.close() }
        runCatching { swapSession?.close() }
        runCatching { enhSession?.close() }
        detSession = null
        recSession = null
        swapSession = null
        enhSession = null
        loadedBackend = null
        activeBackendReport = "Nenahráno"
    }

    private fun buildSessionOptions(
        backend: AiBackend,
        dynamicShapes: Boolean,
    ): Pair<OrtSession.SessionOptions, String> {
        val opts = OrtSession.SessionOptions()
        opts.setOptimizationLevel(
            if (dynamicShapes) OrtSession.SessionOptions.OptLevel.BASIC_OPT
            else OrtSession.SessionOptions.OptLevel.ALL_OPT
        )
        val cores = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
        opts.setIntraOpNumThreads(cores)
        opts.setInterOpNumThreads(1)

        // XNNPACK aborts inside OrtSession::Initialize on dynamic-shape SCRFD models on ARM64
        if (dynamicShapes && backend != AiBackend.NNAPI && backend != AiBackend.QNN) {
            return opts to "CPU (${cores}t)"
        }

        val chosen = when (backend) {
            AiBackend.AUTO -> tryAttachAccelerator(opts, listOf(AiBackend.XNNPACK, AiBackend.NNAPI), cores)
            AiBackend.QNN -> tryAttachAccelerator(opts, listOf(AiBackend.QNN, AiBackend.NNAPI, AiBackend.XNNPACK), cores)
            AiBackend.NNAPI -> tryAttachAccelerator(opts, listOf(AiBackend.NNAPI, AiBackend.XNNPACK), cores)
            AiBackend.XNNPACK -> tryAttachAccelerator(opts, listOf(AiBackend.XNNPACK), cores)
            AiBackend.CPU -> "CPU (${cores}t)"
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
                        opts.addNnapi()
                    }.onFailure {
                        Log.w(TAG, "NNAPI unavailable: ${it.message}")
                    }.isSuccess
                    if (ok) return "NNAPI"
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

    private fun createSessionSafe(
        file: File,
        backend: AiBackend,
        dynamicShapes: Boolean = false,
    ): Pair<OrtSession, String> {
        Log.i(TAG, "Loading model ${file.name} (${file.length() / 1024} KB), backend=$backend, dynamic=$dynamicShapes")
        val (opts, label) = buildSessionOptions(backend, dynamicShapes)
        return try {
            val s = env.createSession(file.absolutePath, opts)
            Log.i(TAG, "Loaded ${file.name} with $label")
            s to label
        } catch (t: Throwable) {
            Log.w(TAG, "Failed to load ${file.name} with $label, falling back to CPU: ${t.message}")
            opts.close()
            val fallback = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
                setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
            }
            env.createSession(file.absolutePath, fallback) to "CPU (fallback)"
        }
    }

    private fun ensureCoreLocked(backend: AiBackend) {
        if (loadedBackend != backend && loadedBackend != null) {
            unload()
        }
        if (detSession == null) {
            val f = modelManager.getModelFile(ModelSpec.DET_500M)
            require(f.exists()) { "Chybí detekční model det_500m.onnx. Stáhni modely v záložce HW & Modely." }
            detSession = createSessionSafe(f, backend, dynamicShapes = true).first
        }
        if (recSession == null) {
            val f = modelManager.getModelFile(ModelSpec.REC_W600K_R50)
            require(f.exists()) { "Chybí rozpoznávací model w600k_r50.onnx. Stáhni modely v záložce Modely." }
            recSession = createSessionSafe(f, backend, dynamicShapes = false).first
        }
        if (swapSession == null) {
            val f = modelManager.getModelFile(ModelSpec.INSWAPPER_128)
            require(f.exists()) { "Chybí swapper model inswapper_128.onnx. Stáhni modely v záložce Modely." }
            val (s, label) = createSessionSafe(f, backend, dynamicShapes = false)
            swapSession = s
            activeBackendReport = label
        }
        if (emapMatrix == null) {
            emapMatrix = loadEmapMatrix()
        }
        loadedBackend = backend
    }

    companion object {
        private const val TAG = "KirkifyORT"
    }

    private fun ensureEnhancerLocked(backend: AiBackend): OrtSession? {
        if (enhSession != null) return enhSession
        val f = modelManager.getModelFile(ModelSpec.GFPGAN_1_4_FP16)
        if (!f.exists()) return null
        // GFPGAN 1.4 FP16 corrupts output channels (magenta artifacts) under XNNPACK on ARM64
        val enhBackend = when (backend) {
            AiBackend.AUTO, AiBackend.XNNPACK -> AiBackend.CPU
            else -> backend
        }
        val (s, _) = createSessionSafe(f, enhBackend, dynamicShapes = false)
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
    ): OnnxTensor {
        val info = session.inputInfo[inputName]?.info as? TensorInfo
        val javaType = info?.type ?: OnnxJavaType.FLOAT
        return if (javaType == OnnxJavaType.FLOAT16) {
            val halfs = ShortArray(data.size) { FaceMath.floatToHalf(data[it]) }
            OnnxTensor.createTensor(env, ShortBuffer.wrap(halfs), shape, OnnxJavaType.FLOAT16)
        } else {
            OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape)
        }
    }

    /** Extract output tensor values as FloatArray regardless of FLOAT or FLOAT16 storage. */
    private fun readOutputAsFloats(tensor: OnnxTensor): FloatArray {
        val info = tensor.info
        return if (info.type == OnnxJavaType.FLOAT16) {
            val bb = tensor.byteBuffer.order(ByteOrder.LITTLE_ENDIAN)
            val sb = bb.asShortBuffer()
            FloatArray(sb.remaining()) { FaceMath.halfToFloat(sb.get()) }
        } else {
            val fb = tensor.floatBuffer
            val arr = FloatArray(fb.remaining())
            fb.get(arr)
            arr
        }
    }

    /** Detect faces and compute their 512-d ArcFace embeddings. */
    suspend fun detectFaces(
        bitmap: Bitmap,
        detSize: Int = 640,
        detThresh: Float = 0.50f,
        backend: AiBackend = AiBackend.AUTO,
        includeThumbnails: Boolean = true,
    ): List<DetectedFace> = withContext(Dispatchers.Default) {
        mutex.withLock {
            ensureCoreLocked(backend)
            var faces = runScrfdDetect(bitmap, detSize, detThresh)
            // Automatic fallback to standard 640px if non-standard detSize missed all faces
            if (faces.isEmpty() && detSize != 640) {
                faces = runScrfdDetect(bitmap, 640, detThresh)
            }
            val w = bitmap.width.coerceAtLeast(1).toFloat()
            val h = bitmap.height.coerceAtLeast(1).toFloat()
            faces.sortedBy { it.bbox[0] }.mapIndexed { idx, raw ->
                val emb = computeEmbeddingLocked(bitmap, raw.kps)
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
    suspend fun swapFaces(
        bitmap: Bitmap,
        sourceEmbedding: FloatArray,
        options: SwapOptions,
        backend: AiBackend = AiBackend.AUTO,
    ): Pair<Bitmap, Int> = withContext(Dispatchers.Default) {
        mutex.withLock {
            ensureCoreLocked(backend)
            var rawFaces = runScrfdDetect(bitmap, options.detSize, options.detThresh)
            if (rawFaces.isEmpty() && options.detSize != 640) {
                rawFaces = runScrfdDetect(bitmap, 640, options.detThresh)
            }
            if (rawFaces.isEmpty()) return@withLock bitmap to 0
            rawFaces = rawFaces.sortedBy { it.bbox[0] }

            val chosen = when {
                !options.swapAllFaces && options.targetEmbeddings.isNotEmpty() -> {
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
            if (chosen.isEmpty()) return@withLock bitmap to 0

            val latent = projectLatentLocked(sourceEmbedding)
            val enhancer = if (options.useEnhancer && options.enhancerBlend > 0.01f) {
                ensureEnhancerLocked(backend)
            } else null

            var working = bitmap.copy(Bitmap.Config.ARGB_8888, true)
            for (face in chosen) {
                val swapMat = FaceMath.estimateSimilarityMatrix(face.kps, FaceMath.INSWAPPER_128)
                val crop128 = FaceMath.warpFace(working, swapMat, 128)
                val swapped128Raw = runInswapperLocked(crop128, latent)
                val swapped128 = if (options.colorMatch) {
                    FaceMath.matchCropColor(swapped128Raw, crop128, strength = 0.45f)
                } else swapped128Raw

                working = FaceMath.pasteBackSoft(working, swapped128, swapMat, feather = options.maskFeather)

                if (enhancer != null) {
                    val enhMat = FaceMath.estimateSimilarityMatrix(face.kps, FaceMath.FFHQ_512)
                    val crop512 = FaceMath.warpFace(working, enhMat, 512)
                    val restored512 = runEnhancerLocked(enhancer, crop512)
                    var blended512 = FaceMath.blendBitmaps(restored512, crop512, options.enhancerBlend)
                    if (options.enhancerBlend >= 0.92f) {
                        blended512 = FaceMath.sharpenCrop(blended512, 0.24f)
                    }
                    working = FaceMath.pasteBackSoft(working, blended512, enhMat, feather = options.maskFeather)
                }
            }
            working to chosen.size
        }
    }

    private data class RawFace(val bbox: FloatArray, val kps: Array<FloatArray>, val score: Float)

    private fun runScrfdDetect(bitmap: Bitmap, detSize: Int, thresh: Float): List<RawFace> {
        val session = detSession ?: return emptyList()
        val imRatio = bitmap.height.toFloat() / bitmap.width.toFloat()
        val modelSize = detSize.coerceIn(160, 1024)
        val newW: Int
        val newH: Int
        if (imRatio > 1f) {
            newH = modelSize
            newW = (newH / imRatio).roundToInt().coerceAtLeast(1)
        } else {
            newW = modelSize
            newH = (newW * imRatio).roundToInt().coerceAtLeast(1)
        }
        val detScale = newH.toFloat() / bitmap.height.toFloat()

        val canvasBmp = Bitmap.createBitmap(modelSize, modelSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(canvasBmp)
        canvas.drawColor(Color.BLACK)
        val scaled = Bitmap.createScaledBitmap(bitmap, newW, newH, true)
        canvas.drawBitmap(scaled, 0f, 0f, null)

        val pixels = IntArray(modelSize * modelSize)
        canvasBmp.getPixels(pixels, 0, modelSize, 0, 0, modelSize, modelSize)
        val hw = modelSize * modelSize
        val inputData = FloatArray(3 * hw)
        for (i in 0 until hw) {
            val p = pixels[i]
            inputData[i] = (((p shr 16) and 0xFF) - 127.5f) / 128f
            inputData[hw + i] = (((p shr 8) and 0xFF) - 127.5f) / 128f
            inputData[2 * hw + i] = ((p and 0xFF) - 127.5f) / 128f
        }

        val inputName = session.inputNames.first()
        val shape = longArrayOf(1, 3, modelSize.toLong(), modelSize.toLong())
        val candidates = mutableListOf<RawFace>()
        val strides = intArrayOf(8, 16, 32)
        val fmc = strides.size
        val numAnchors = 2

        createTypedTensor(session, inputName, inputData, shape).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { results ->
                val outputs = results.map { readOutputAsFloats(it.value as OnnxTensor) }
                if (outputs.size < fmc * 3) return emptyList()
                val scoreNans = outputs[0].count { it.isNaN() }
                if (scoreNans > 0) Log.w(TAG, "det_500m output has $scoreNans NaNs!")

                for (sIdx in 0 until fmc) {
                    val stride = strides[sIdx]
                    val scores = outputs[sIdx]
                    val boxes = outputs[sIdx + fmc]
                    val kpss = outputs[sIdx + fmc * 2]

                    val featH = modelSize / stride
                    val featW = modelSize / stride
                    val total = featH * featW * numAnchors
                    if (scores.size < total) continue

                    for (y in 0 until featH) {
                        for (x in 0 until featW) {
                            val ax = x * stride.toFloat()
                            val ay = y * stride.toFloat()
                            for (a in 0 until numAnchors) {
                                val row = (y * featW + x) * numAnchors + a
                                val sc = scores[row]
                                if (sc < thresh) continue

                                val bOff = row * 4
                                val x1 = (ax - boxes[bOff] * stride) / detScale
                                val y1 = (ay - boxes[bOff + 1] * stride) / detScale
                                val x2 = (ax + boxes[bOff + 2] * stride) / detScale
                                val y2 = (ay + boxes[bOff + 3] * stride) / detScale

                                val kOff = row * 10
                                val kps = Array(5) { k ->
                                    floatArrayOf(
                                        (ax + kpss[kOff + k * 2] * stride) / detScale,
                                        (ay + kpss[kOff + k * 2 + 1] * stride) / detScale,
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
        val session = recSession ?: return FloatArray(512)
        val mat = FaceMath.estimateSimilarityMatrix(kps, FaceMath.ARCFACE_112)
        val crop = FaceMath.warpFace(bitmap, mat, 112)
        val pixels = IntArray(112 * 112)
        crop.getPixels(pixels, 0, 112, 0, 0, 112, 112)
        val hw = 112 * 112
        val data = FloatArray(3 * hw)
        for (i in 0 until hw) {
            val p = pixels[i]
            data[i] = (((p shr 16) and 0xFF) - 127.5f) / 127.5f
            data[hw + i] = (((p shr 8) and 0xFF) - 127.5f) / 127.5f
            data[2 * hw + i] = ((p and 0xFF) - 127.5f) / 127.5f
        }
        val inputName = session.inputNames.first()
        createTypedTensor(session, inputName, data, longArrayOf(1, 3, 112, 112)).use { t ->
            session.run(mapOf(inputName to t)).use { res ->
                val raw = readOutputAsFloats(res[0] as OnnxTensor)
                val nanInf = raw.count { !it.isFinite() }
                if (nanInf > 0) Log.w(TAG, "w600k_mbf output has $nanInf non-finite values!")
                return FaceMath.l2Normalize(raw)
            }
        }
    }

    private fun projectLatentLocked(normedEmb: FloatArray): FloatArray {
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
        return FaceMath.l2Normalize(out)
    }

    private fun runInswapperLocked(crop128: Bitmap, latent512: FloatArray): Bitmap {
        val session = swapSession ?: return crop128
        val size = 128
        val hw = size * size
        val pixels = IntArray(hw)
        crop128.getPixels(pixels, 0, size, 0, 0, size, size)
        val blob = FloatArray(3 * hw)
        for (i in 0 until hw) {
            val p = pixels[i]
            blob[i] = ((p shr 16) and 0xFF) / 255f
            blob[hw + i] = ((p shr 8) and 0xFF) / 255f
            blob[2 * hw + i] = (p and 0xFF) / 255f
        }

        val inputNames = session.inputNames.toList()
        val targetName = inputNames.firstOrNull { it.contains("target", ignoreCase = true) } ?: inputNames[0]
        val sourceName = inputNames.firstOrNull { it.contains("source", ignoreCase = true) } ?: inputNames[1]
        val tType = (session.inputInfo[targetName]?.info as? TensorInfo)?.type
        val sType = (session.inputInfo[sourceName]?.info as? TensorInfo)?.type
        val latentNans = latent512.count { !it.isFinite() }
        val blobNans = blob.count { !it.isFinite() }
        Log.i(TAG, "inswapper inputs: latentNans=$latentNans blobNans=$blobNans latentMin=${latent512.filter { it.isFinite() }.minOrNull()} latentMax=${latent512.filter { it.isFinite() }.maxOrNull()}")

        createTypedTensor(session, targetName, blob, longArrayOf(1, 3, 128, 128)).use { tTarget ->
            createTypedTensor(session, sourceName, latent512, longArrayOf(1, 512)).use { tSource ->
                session.run(mapOf(targetName to tTarget, sourceName to tSource)).use { res ->
                    val outTensor = res[0] as OnnxTensor
                    val out = readOutputAsFloats(outTensor)
                    val nanCount = out.count { it.isNaN() || it.isInfinite() }
                    Log.i(
                        TAG,
                        "inswapper tType=$tType sType=$sType outType=${outTensor.info.type} size=${out.size} nanInf=$nanCount min=${out.filter { it.isFinite() }.minOrNull()} max=${out.filter { it.isFinite() }.maxOrNull()}",
                    )
                    val outPx = IntArray(hw)
                    for (i in 0 until hw) {
                        val r = FaceMath.toByteChannel(out[i] * 255f)
                        val g = FaceMath.toByteChannel(out[hw + i] * 255f)
                        val b = FaceMath.toByteChannel(out[2 * hw + i] * 255f)
                        outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                    }
                    val bmp = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
                    bmp.setPixels(outPx, 0, size, 0, 0, size, size)
                    return bmp
                }
            }
        }
    }

    private fun runEnhancerLocked(session: OrtSession, crop512: Bitmap): Bitmap {
        val size = 512
        val hw = size * size
        val pixels = IntArray(hw)
        crop512.getPixels(pixels, 0, size, 0, 0, size, size)
        val blob = FloatArray(3 * hw)
        for (i in 0 until hw) {
            val p = pixels[i]
            blob[i] = (((p shr 16) and 0xFF) / 127.5f) - 1f
            blob[hw + i] = (((p shr 8) and 0xFF) / 127.5f) - 1f
            blob[2 * hw + i] = ((p and 0xFF) / 127.5f) - 1f
        }
        val inputName = session.inputNames.first()
        createTypedTensor(session, inputName, blob, longArrayOf(1, 3, 512, 512)).use { t ->
            session.run(mapOf(inputName to t)).use { res ->
                val outTensor = res[0] as OnnxTensor
                val out = readOutputAsFloats(outTensor)
                val nanCount = out.count { !it.isFinite() }
                if (nanCount > 0) {
                    Log.w(TAG, "gfpgan outType=${outTensor.info.type} size=${out.size} nanInf=$nanCount")
                }
                if (nanCount > out.size / 10) {
                    Log.w(TAG, "gfpgan output severely corrupted ($nanCount/${out.size}), skipping enhance")
                    return crop512
                }
                val outPx = IntArray(hw)
                for (i in 0 until hw) {
                    val r = FaceMath.toByteChannel((out[i].coerceIn(-1f, 1f) + 1f) * 127.5f)
                    val g = FaceMath.toByteChannel((out[hw + i].coerceIn(-1f, 1f) + 1f) * 127.5f)
                    val b = FaceMath.toByteChannel((out[2 * hw + i].coerceIn(-1f, 1f) + 1f) * 127.5f)
                    outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
                val bmp = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
                bmp.setPixels(outPx, 0, size, 0, 0, size, size)
                return bmp
            }
        }
    }
}
