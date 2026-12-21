package xyz.nexpid.kirkify.data

import android.content.Context
import xyz.nexpid.kirkify.BuildConfig
import android.os.StatFs
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.ensureActive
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
    val bytes: Long,
    val sha256: String,
    val required: Boolean,
) {
    DET_500M(
        id = "det_500m",
        displayName = "SCRFD Detektor (buffalo_s)",
        description = "Rychlá mobilní detekce obličejů a landmarků (povinný).",
        fileName = "det_500m.onnx",
        url = "https://huggingface.co/deepghs/insightface/resolve/4e1f33d3fe0e50a0945f3a53ab94ae8977ae7ddb/buffalo_s/det_500m.onnx",
        approxSizeMb = 3,
        bytes = 2524817L,
        sha256 = "5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a",
        required = true,
    ),
    REC_W600K_R50(
        id = "w600k_r50",
        displayName = "ArcFace ResNet50 (buffalo_l)",
        description = "Přesný model identity kompatibilní s INSwapperem (povinný).",
        fileName = "w600k_r50.onnx",
        url = "https://huggingface.co/deepghs/insightface/resolve/4e1f33d3fe0e50a0945f3a53ab94ae8977ae7ddb/buffalo_l/w600k_r50.onnx",
        approxSizeMb = 167,
        bytes = 174383860L,
        sha256 = "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
        required = true,
    ),
    INSWAPPER_128(
        id = "inswapper_128",
        displayName = "INSwapper 128 ONNX",
        description = "Hlavní oficiální model pro výměnu obličejů (povinný).",
        fileName = "inswapper_128.onnx",
        url = "https://bk4vz20t6s.ufs.sh/f/5eVwDsd8R3jL5kumGF8R3jLVwUJfdOu8cQ4ymMqAFeW7zrEX",
        approxSizeMb = 529,
        bytes = 554253681L,
        sha256 = "e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af",
        required = true,
    ),
    GFPGAN_1_4_FP16(
        id = "gfpgan_1.4_fp16",
        displayName = "GFPGAN 1.4 FP16 (HD Enhancer)",
        description = "AI doostření obličejů do 512×512 HD. Volitelné, poloviční velikost oproti PC verzi.",
        fileName = "gfpgan_1.4_fp16.onnx",
        url = "https://huggingface.co/Lakes0001/ai-photo-models/resolve/ab80c4d0cc7f210e1c8c6100ee008eaa51b5e347/gfpgan_1.4_fp16.onnx",
        approxSizeMb = 162,
        bytes = 170261734L,
        sha256 = "a94d1ae4353e9fee4f7dae2639bf9b3311188eab3d40b9ec8cc821e8aa42db3c",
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
    init {
        // Only this application process writes to the model directory.
        modelsDir.listFiles()?.filter { it.name.endsWith(".part") }?.forEach { it.delete() }
    }
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val jobs = mutableMapOf<String, Job>()

    private val _states = MutableStateFlow(buildInitialStates())
    val states: StateFlow<List<ModelUiState>> = _states.asStateFlow()

    private fun buildInitialStates(): List<ModelUiState> = ModelSpec.entries.map { spec ->
        val file = getModelFile(spec)
        val ok = isInstalled(spec)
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
        return f.isFile && f.length() == spec.bytes
    }

    fun requiredModelsReady(): Boolean =
        ModelSpec.entries.filter { it.required }.all { isInstalled(it) }

    @Synchronized
    fun startDownload(spec: ModelSpec) {
        if (jobs.containsKey(spec.id) || isInstalled(spec)) return
        updateState(spec) { ModelUiState(spec, DownloadStatus.DOWNLOADING, totalBytes = spec.bytes) }
        val download = scope.launch(start = CoroutineStart.LAZY) {
            val owner = checkNotNull(coroutineContext[Job])
            val target = getModelFile(spec)
            // A cancelled reader may still be returning from a blocking network call.
            val part = File(modelsDir, "${spec.fileName}.${java.util.UUID.randomUUID()}.part")
            try {
                check(StatFs(modelsDir.absolutePath).availableBytes >= spec.bytes) { "Nedostatek místa pro model." }
                val conn = openFollowingRedirects(spec.url)
                try {
                    check(conn.responseCode == 200) { "Server vrátil HTTP ${conn.responseCode}" }
                    val startNs = System.nanoTime()
                    var lastEmitNs = startNs
                    conn.inputStream.use { input ->
                        FileOutputStream(part).use { output ->
                            copyModel(input, output, spec.bytes, spec.sha256) { downloaded ->
                                val now = System.nanoTime()
                                if (now - lastEmitNs >= 250_000_000L) {
                                    lastEmitNs = now
                                    val speed = downloaded / (1024.0 * 1024) / ((now - startNs) / 1e9)
                                    synchronized(this@ModelManager) {
                                        if (jobs[spec.id] === owner) updateState(spec) {
                                            it.copy(progress = downloaded.toFloat() / spec.bytes,
                                                speedMbps = speed.toFloat(), downloadedBytes = downloaded)
                                        }
                                    }
                                }
                            }
                        }
                    }
                } finally {
                    conn.disconnect()
                }
                synchronized(this@ModelManager) {
                    owner.ensureActive()
                    check(jobs[spec.id] === owner)
                    check(part.renameTo(target)) { "Model se nepodařilo uložit." }
                    jobs.remove(spec.id)
                    updateState(spec) {
                        ModelUiState(spec, DownloadStatus.INSTALLED, progress = 1f,
                            downloadedBytes = spec.bytes, totalBytes = spec.bytes)
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                synchronized(this@ModelManager) {
                    if (jobs[spec.id] === owner) {
                        jobs.remove(spec.id)
                        updateState(spec) {
                            ModelUiState(spec, DownloadStatus.ERROR, error = e.message ?: "Stahování selhalo")
                        }
                    }
                }
            } finally {
                part.delete()
            }
        }
        jobs[spec.id] = download
        download.start()
    }

    fun downloadRecommended(requiredOnly: Boolean = false) {
        ModelSpec.entries.filter { !requiredOnly || it.required }.forEach(::startDownload)
    }

    @Synchronized
    fun cancelDownload(spec: ModelSpec) {
        val task = jobs.remove(spec.id) ?: return
        task.cancel()
        updateState(spec) { ModelUiState(spec, DownloadStatus.NOT_INSTALLED) }
    }

    @Synchronized
    fun deleteModel(spec: ModelSpec) {
        cancelDownload(spec)
        val file = getModelFile(spec)
        if (file.exists() && !file.delete()) {
            updateState(spec) { it.copy(error = "Model nelze smazat.") }
            return
        }
        updateState(spec) { ModelUiState(spec, DownloadStatus.NOT_INSTALLED) }
    }

    private fun openFollowingRedirects(urlStr: String, maxRedirects: Int = 8): HttpURLConnection {
        var current = urlStr
        repeat(maxRedirects) {
            require(URL(current).protocol == "https") { "Nezabezpečené přesměrování." }
            val conn = (URL(current).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = 20_000
                readTimeout = 60_000
                setRequestProperty("User-Agent", "KirkifyAndroid/${BuildConfig.VERSION_NAME}")
                setRequestProperty("Accept-Encoding", "identity")
            }
            val code = try { conn.responseCode } catch (e: Exception) {
                conn.disconnect()
                throw e
            }
            if (code in listOf(301, 302, 303, 307, 308)) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank()) throw IllegalStateException("Prázdné přesměrování ($code)")
                current = URL(URL(current), loc).toString()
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
