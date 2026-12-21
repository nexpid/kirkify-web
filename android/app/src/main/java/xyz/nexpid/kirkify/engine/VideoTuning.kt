package xyz.nexpid.kirkify.engine

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.roundToInt

internal fun isMediaTek(socMaker: String, soc: String, hardware: String): Boolean {
    return listOf(socMaker, soc, hardware).any {
        it.contains("mediatek", ignoreCase = true) ||
            it.contains("dimensity", ignoreCase = true) ||
            it.startsWith("mt6", ignoreCase = true) ||
            it.startsWith("mt8", ignoreCase = true)
    }
}

/** SCRFD's three feature grids need multiples of 32. Keep the image at the origin. */
internal data class DetectorSize(val width: Int, val height: Int, val inputW: Int, val inputH: Int)

internal fun detectorSize(w: Int, h: Int, requested: Int, trimPadding: Boolean): DetectorSize {
    val side = requested.coerceIn(160, 1024)
    val scale = side.toDouble() / maxOf(w, h)
    val width = (w * scale).roundToInt().coerceAtLeast(1)
    val height = (h * scale).roundToInt().coerceAtLeast(1)
    fun padded(value: Int) = if (trimPadding) ((value + 31) / 32 * 32).coerceAtLeast(96) else side
    return DetectorSize(width, height, padded(width), padded(height))
}

/**
 * Owned by one render. Cache raw model output, never the pooled video frame.
 * Compare to the last actual inference, so small changes cannot accumulate indefinitely.
 */
internal class VideoSwapCache {
    private val reference = IntArray(128 * 128)
    private val output = IntArray(128 * 128)
    private val box = FloatArray(4)
    private var referenceUs = 0L
    private var usesLeft = 0

    fun clear() { usesLeft = 0 }

    fun save(ptsUs: Long, bbox: FloatArray, pixels: IntArray, result: IntArray) {
        referenceUs = ptsUs
        bbox.copyInto(box)
        pixels.copyInto(reference)
        result.copyInto(output)
        usesLeft = 2
    }

    fun lookup(ptsUs: Long, bbox: FloatArray, pixels: IntArray): IntArray? {
        if (usesLeft == 0 || ptsUs - referenceUs !in 1L..90_000L) return null
        val w = box[2] - box[0]
        val h = box[3] - box[1]
        if (w <= 0 || h <= 0) return null
        for (i in box.indices) {
            if (abs(box[i] - bbox[i]) > 0.12f * (if (i % 2 == 0) w else h)) return null
        }
        // Check separate 16x16 regions to catch local changes such as a moving mouth.
        var total = 0
        for (top in 16 until 112 step 16) {
            for (left in 16 until 112 step 16) {
                var error = 0
                for (y in top until top + 16 step 2) {
                    for (x in left until left + 16 step 2) {
                        val index = y * 128 + x
                        val a = reference[index]
                        val b = pixels[index]
                        error += abs((a and 255) - (b and 255)) +
                            abs(((a shr 8) and 255) - ((b shr 8) and 255)) +
                            abs(((a shr 16) and 255) - ((b shr 16) and 255))
                    }
                }
                if (error > 64 * 3 * 18) return null
                total += error
            }
        }
        if (total > 36 * 64 * 3 * 8) return null
        usesLeft--
        return output
    }
}

/** One instance per video, used only by the inference stage. */
internal class VideoInference(val turbo: Boolean) {
    val cache = if (turbo) VideoSwapCache() else null
    var detectNs = 0L
    var identifyNs = 0L
    var swapNs = 0L
    var enhanceNs = 0L
    var reused = 0

    fun summary(frames: Int): String {
        val divisor = frames.coerceAtLeast(1) * 1_000_000L
        return buildString {
            if (turbo) append("Turbo • ")
            append("Průměr na snímek (ms)\nDetekce ${detectNs / divisor}")
            if (identifyNs > 0) append(" • Výběr ${identifyNs / divisor}")
            append(" • Výměna ${swapNs / divisor}")
            if (enhanceNs > 0) append(" • HD ${enhanceNs / divisor}")
            if (turbo) append("\nOpakovaně použité výřezy: $reused")
        }
    }
}

/** ORT otherwise allocates native storage on every call with a heap-backed FloatBuffer. */
internal class DirectFloatInput {
    private var storage: FloatBuffer? = null

    fun fill(data: FloatArray): FloatBuffer {
        val buffer = storage?.takeIf { it.capacity() >= data.size }
            ?: ByteBuffer.allocateDirect(data.size * Float.SIZE_BYTES)
                .order(ByteOrder.nativeOrder()).asFloatBuffer().also { storage = it }
        buffer.clear()
        buffer.put(data)
        buffer.flip()
        return buffer
    }
}
