package xyz.nexpid.kirkify.engine

import java.io.BufferedWriter
import java.util.Locale

internal enum class Stage(val label: String) {
    DECODE("Dekódování"),
    CONVERT("YUV a příprava detektoru"),
    DETECT("Detekce a body"),
    IDENTIFY("Výběr osoby"),
    ALIGN("Zarovnání a vstup"),
    SWAP("INSwapper ORT"),
    OUTPUT("Čtení výstupu"),
    ENHANCE("GFPGAN včetně vložení"),
    BLEND("Barvy, maska a vložení"),
    ENCODE("YUV, enkodér a MP4"),
}

/** A single frame is owned by only one pipeline stage at a time. */
internal class FrameSample {
    val ns = LongArray(Stage.entries.size)
    fun add(stage: Stage, elapsed: Long) { ns[stage.ordinal] += elapsed }
    fun since(stage: Stage, start: Long) = add(stage, System.nanoTime() - start)
}

/** Only the encoding coroutine writes to this object. No per-frame sorting. */
internal class FrameProfile(private val writer: BufferedWriter? = null) {
    private var count = 0
    private val sums = LongArray(Stage.entries.size)
    private val samples = Array(sums.size) { LongArray(256) }
    init {
        writer?.appendLine("pts_us,faces," + Stage.entries.joinToString(",") { it.name.lowercase() + "_ms" } +
            ",backend,swap_nodes")
    }

    fun record(pts: Long, faces: Int, sample: FrameSample, backend: String, nodes: String) {
        writer?.append("$pts,$faces")
        for (i in sums.indices) {
            if (count == samples[i].size) samples[i] = samples[i].copyOf(count * 2)
            val value = sample.ns[i]
            sums[i] += value
            samples[i][count] = value
            writer?.append(",${value / 1e6}")
        }
        writer?.appendLine(",${backend.replace(',', ' ')},${nodes.replace(',', ' ')}")
        count++
    }

    fun meanMs(stage: Stage) = sums[stage.ordinal].toDouble() / count.coerceAtLeast(1) / 1e6
    fun p95Ms(stage: Stage): Double {
        if (count == 0) return 0.0
        val sorted = samples[stage.ordinal].copyOf(count)
        sorted.sort()
        return sorted[((count * 95L + 99) / 100).toInt() - 1] / 1e6
    }

    fun summary(final: Boolean) = buildString {
        append(if (final) "Průměr / p95 v ms" else "Průměr v ms")
        append(" • $count snímků")
        for (stage in Stage.entries) {
            append("\n${stage.label}  ")
            append("%.2f".format(Locale.US, meanMs(stage)))
            if (final) append(" / %.2f".format(Locale.US, p95Ms(stage)))
        }
    }
}
