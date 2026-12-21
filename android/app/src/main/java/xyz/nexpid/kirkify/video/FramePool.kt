package xyz.nexpid.kirkify.video

/** Spend up to a quarter of the app heap on reusable frames, capped at 64 MiB. */
internal fun framePoolSize(width: Int, height: Int, heapBytes: Long): Int {
    val budget = minOf(heapBytes / 4, 64L * 1024 * 1024)
    val frameBytes = 4L * width * height
    return (budget / frameBytes).coerceIn(2L, 4L).toInt()
}
