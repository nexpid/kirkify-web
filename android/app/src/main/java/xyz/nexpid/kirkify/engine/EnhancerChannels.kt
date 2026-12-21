package xyz.nexpid.kirkify.engine

/** FP16 has only 65,536 bit patterns. Precompute conversion and preserve the invalid-pixel check. */
internal object EnhancerChannels {
    val input = ShortArray(256) { FaceMath.floatToHalf(it * (1f / 127.5f) - 1f) }

    private val output = IntArray(65536) {
        val value = FaceMath.halfToFloat(it.toShort())
        val channel = FaceMath.toByteChannel((value.coerceIn(-1f, 1f) + 1f) * 127.5f)
        if (value.isFinite()) channel else channel or 256
    }

    fun unpack(rgb: ShortArray, pixels: IntArray): Int {
        val n = pixels.size
        var invalid = 0
        for (i in pixels.indices) {
            val r = output[rgb[i].toInt() and 65535]
            val g = output[rgb[n + i].toInt() and 65535]
            val b = output[rgb[2 * n + i].toInt() and 65535]
            invalid += (r or g or b) ushr 8
            pixels[i] = (255 shl 24) or ((r and 255) shl 16) or ((g and 255) shl 8) or (b and 255)
        }
        return invalid
    }
}
