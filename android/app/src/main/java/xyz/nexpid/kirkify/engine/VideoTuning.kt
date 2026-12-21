package xyz.nexpid.kirkify.engine

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.roundToInt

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
