package xyz.nexpid.kirkify.data

import android.content.Context
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

enum class ModelSpec(
    val id: String,
    val displayName: String,
    val description: String,
    val fileName: String,
    val url: String,
    val approxSizeMb: Int,
    val required: Boolean,
) {
    DET_500M(
        id = "det_500m",
        displayName = "SCRFD Detektor (buffalo_s)",
        description = "Rychlá mobilní detekce obličejů a landmarků (povinný).",
        fileName = "det_500m.onnx",
        url = "https://huggingface.co/deepghs/insightface/resolve/4e1f33d3fe0e50a0945f3a53ab94ae8977ae7ddb/buffalo_s/det_500m.onnx",
        approxSizeMb = 3,
        required = true,
    ),
    REC_W600K_R50(
        id = "w600k_r50",
        displayName = "ArcFace ResNet50 (buffalo_l)",
        description = "Přesný model identity kompatibilní s INSwapperem (povinný).",
        fileName = "w600k_r50.onnx",
        url = "https://huggingface.co/deepghs/insightface/resolve/4e1f33d3fe0e50a0945f3a53ab94ae8977ae7ddb/buffalo_l/w600k_r50.onnx",
        approxSizeMb = 167,
        required = true,
    ),
    INSWAPPER_128(
        id = "inswapper_128",
        displayName = "INSwapper 128 ONNX",
        description = "Hlavní oficiální model pro výměnu obličejů (povinný).",
        fileName = "inswapper_128.onnx",
        url = "https://bk4vz20t6s.ufs.sh/f/5eVwDsd8R3jL5kumGF8R3jLVwUJfdOu8cQ4ymMqAFeW7zrEX",
        approxSizeMb = 529,
        required = true,
    ),
    GFPGAN_1_4_FP16(
        id = "gfpgan_1.4_fp16",
        displayName = "GFPGAN 1.4 FP16 (HD Enhancer)",
        description = "AI doostření obličejů do 512×512 HD. Volitelné, poloviční velikost oproti PC verzi.",
        fileName = "gfpgan_1.4_fp16.onnx",
        url = "https://huggingface.co/Lakes0001/ai-photo-models/resolve/ab80c4d0cc7f210e1c8c6100ee008eaa51b5e347/gfpgan_1.4_fp16.onnx",
        approxSizeMb = 162,
        required = false,
    ),
}

enum class DownloadStatus { NOT_INSTALLED, DOWNLOADING, INSTALLED, ERROR }

data class ModelUiState(
    val spec: ModelSpec,
    val status: DownloadStatus,
    val progress: Float = 0f,
    val speedMbps: Float = 0f,
    val downloadedBytes: Long = 0L,
    val totalBytes: Long = 0L,
    val error: String? = null,
)

class ModelManager(context: Context) {
    private val modelsDir = File(context.filesDir, "models").apply { mkdirs() }
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val jobs = mutableMapOf<String, Job>()

    private val _states = MutableStateFlow(buildInitialStates())
    val states: StateFlow<List<ModelUiState>> = _states.asStateFlow()

    private fun buildInitialStates(): List<ModelUiState> = ModelSpec.entries.map { spec ->
        val file = getModelFile(spec)
        val ok = file.exists() && file.length() > 1024L
        ModelUiState(
            spec = spec,
            status = if (ok) DownloadStatus.INSTALLED else DownloadStatus.NOT_INSTALLED,
            progress = if (ok) 1f else 0f,
            downloadedBytes = if (ok) file.length() else 0L,
            totalBytes = if (ok) file.length() else 0L,
        )
    }

    fun getModelFile(spec: ModelSpec): File = File(modelsDir, spec.fileName)

    fun isInstalled(spec: ModelSpec): Boolean {
        val f = getModelFile(spec)
        return f.exists() && f.length() > 1024L
    }

    fun requiredModelsReady(): Boolean =
        ModelSpec.entries.filter { it.required }.all { isInstalled(it) }

    fun refresh() {
        _states.value = buildInitialStates()
    }

    fun startDownload(spec: ModelSpec) {
        if (jobs[spec.id]?.isActive == true) return
        updateState(spec) {
            it.copy(status = DownloadStatus.DOWNLOADING, progress = 0f, speedMbps = 0f, error = null)
        }
        jobs[spec.id] = scope.launch {
            val target = getModelFile(spec)
            val part = File(modelsDir, "${spec.fileName}.part")
            try {
                val conn = openFollowingRedirects(spec.url)
                try {
                    val code = conn.responseCode
                    if (code !in 200..299) {
                        throw IllegalStateException("Server vrátil HTTP $code")
                    }
                    val total = conn.contentLengthLong.coerceAtLeast(0L)
                    var downloaded = 0L
                    val startNs = System.nanoTime()
                    var lastEmitNs = 0L

                    conn.inputStream.use { input ->
                        FileOutputStream(part).use { output ->
                            val buf = ByteArray(128 * 1024)
                            while (true) {
                                val read = input.read(buf)
                                if (read == -1) break
                                output.write(buf, 0, read)
                                downloaded += read
                                val now = System.nanoTime()
                                if (now - lastEmitNs >= 200_000_000L) {
                                    lastEmitNs = now
                                    val elapsedSec = ((now - startNs) / 1e9).coerceAtLeast(0.001)
                                    val speed = ((downloaded / (1024.0 * 1024.0)) / elapsedSec).toFloat()
                                    val pct = if (total > 0) (downloaded.toFloat() / total).coerceIn(0f, 1f) else 0f
                                    updateState(spec) {
                                        it.copy(
                                            status = DownloadStatus.DOWNLOADING,
                                            progress = pct,
                                            speedMbps = speed,
                                            downloadedBytes = downloaded,
                                            totalBytes = total,
                                        )
                                    }
                                }
                            }
                        }
                    }
                    if (!part.renameTo(target)) {
                        part.copyTo(target, overwrite = true)
                        part.delete()
                    }
                    updateState(spec) {
                        it.copy(
                            status = DownloadStatus.INSTALLED,
                            progress = 1f,
                            speedMbps = 0f,
                            downloadedBytes = target.length(),
                            totalBytes = target.length(),
                            error = null,
                        )
                    }
                } finally {
                    conn.disconnect()
                }
            } catch (_: CancellationException) {
                part.delete()
                updateState(spec) {
                    it.copy(status = DownloadStatus.NOT_INSTALLED, progress = 0f, speedMbps = 0f, error = null)
                }
            } catch (t: Throwable) {
                part.delete()
                updateState(spec) {
                    it.copy(
                        status = DownloadStatus.ERROR,
                        progress = 0f,
                        speedMbps = 0f,
                        error = t.message ?: "Stahování selhalo",
                    )
                }
            } finally {
                jobs.remove(spec.id)
            }
        }
    }

    fun downloadRecommended() {
        ModelSpec.entries.forEach { spec ->
            if (!isInstalled(spec) && jobs[spec.id]?.isActive != true) {
                startDownload(spec)
            }
        }
    }

    fun cancelDownload(spec: ModelSpec) {
        jobs.remove(spec.id)?.cancel()
    }

    fun deleteModel(spec: ModelSpec) {
        cancelDownload(spec)
        getModelFile(spec).delete()
        File(modelsDir, "${spec.fileName}.part").delete()
        updateState(spec) {
            it.copy(
                status = DownloadStatus.NOT_INSTALLED,
                progress = 0f,
                speedMbps = 0f,
                downloadedBytes = 0L,
                totalBytes = 0L,
                error = null,
            )
        }
    }

    private fun openFollowingRedirects(urlStr: String, maxRedirects: Int = 8): HttpURLConnection {
        var current = urlStr
        repeat(maxRedirects) {
            val conn = (URL(current).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = 20_000
                readTimeout = 60_000
                setRequestProperty("User-Agent", "KirkifyAndroid/0.1")
            }
            val code = conn.responseCode
            if (code in listOf(301, 302, 303, 307, 308)) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank()) throw IllegalStateException("Prázdné přesměrování ($code)")
                current = if (loc.startsWith("http")) loc else URL(URL(current), loc).toString()
            } else {
                return conn
            }
        }
        throw IllegalStateException("Příliš mnoho přesměrování")
    }

    private fun updateState(spec: ModelSpec, transform: (ModelUiState) -> ModelUiState) {
        _states.update { list ->
            list.map { if (it.spec == spec) transform(it) else it }
        }
    }
}
