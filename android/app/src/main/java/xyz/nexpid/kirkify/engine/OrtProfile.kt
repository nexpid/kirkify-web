package xyz.nexpid.kirkify.engine

import ai.onnxruntime.OrtSession
import android.util.Log
import org.json.JSONArray
import java.io.File

/** Count unique post-optimization kernels, not original ONNX nodes inside fused partitions. */
internal class OrtProfile(private val dir: File) {
    var report = "ORT • čeká na první výměnu"
        private set
    private var active: OrtSession? = null
    private var providers = emptySet<String>()
    fun hasProvider(name: String) = providers.any { it.equals(name, ignoreCase = true) }

    fun start(options: OrtSession.SessionOptions): Boolean {
        providers = emptySet()
        report = "ORT • profil nedostupný"
        return runCatching {
            options.enableProfiling(File(dir, "kirkify-swap").absolutePath)
            report = "ORT • čeká na první výměnu"
            true
        }.getOrDefault(false)
    }

    fun attach(session: OrtSession) { active = session }

    fun finish(session: OrtSession) {
        if (session !== active) return
        active = null
        report = runCatching {
            val file = File(session.endProfiling())
            check(file.parentFile == dir && file.name.startsWith("kirkify-swap") && file.isFile)
            try {
                check(file.length() in 1..16_777_216L)
                val trace = JSONArray(file.readText())
                val counts = sortedMapOf<String, MutableSet<String>>()
                for (i in 0 until trace.length()) {
                    val event = trace.getJSONObject(i)
                    if (event.optString("cat") != "Node") continue
                    val args = event.optJSONObject("args") ?: continue
                    val provider = args.optString("provider").removeSuffix("ExecutionProvider")
                    if (provider.isBlank()) continue
                    val node = args.optString("node_index").ifBlank { event.optString("name") }
                    counts.getOrPut(provider) { mutableSetOf() }.add(node)
                }
                check(counts.isNotEmpty())
                providers = counts.keys.toSet()
                counts.entries.joinToString(" • ", prefix = "ORT • ") { (ep, nodes) -> "$ep ${nodes.size}" }
            } finally {
                file.delete()
            }
        }.onFailure { Log.w("KirkifyORT", "Cannot read ORT profile", it) }
            .getOrDefault("ORT • profil nedostupný")
        Log.i("KirkifyORT", report)
    }
}
