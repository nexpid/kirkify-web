package xyz.nexpid.kirkify.engine

import kotlin.math.abs

/** Measure only the swapper. A missing time is never eligible for recommendation. */
data class BackendResult(val backend: AiBackend, val nanos: Long? = null, val reason: String? = null)

data class BenchmarkState(
    val running: AiBackend? = null,
    val results: List<BackendResult> = emptyList(),
    val message: String? = null,
) {
    val fastest: BackendResult?
        get() = if (running != null || message != null) null else
            results.filter { (it.nanos ?: 0) > 0 }.minByOrNull { it.nanos!! }
}

internal object BackendBenchmark {
    val candidates = listOf(AiBackend.CPU, AiBackend.XNNPACK, AiBackend.GPU, AiBackend.NNAPI)

    // Fixed inputs with nonzero variance, independent of user photos and the random source mode.
    fun fillTestPattern(pixels: IntArray) {
        for (i in pixels.indices) {
            val x = i % 128
            val y = i / 128
            pixels[i] = (255 shl 24) or (x shl 17) or (y shl 9) or (x + y)
        }
    }

    /** Reject gross output corruption while allowing minor FP16 rounding differences. */
    fun agrees(reference: IntArray, actual: IntArray): Boolean {
        if (reference.isEmpty() || reference.size != actual.size) return false
        var error = 0L
        for (i in actual.indices) {
            val a = reference[i]
            val b = actual[i]
            error += abs((a and 255) - (b and 255)) +
                abs(((a shr 8) and 255) - ((b shr 8) and 255)) +
                abs(((a shr 16) and 255) - ((b shr 16) and 255))
        }
        return error <= 8L * 3 * actual.size
    }
}
