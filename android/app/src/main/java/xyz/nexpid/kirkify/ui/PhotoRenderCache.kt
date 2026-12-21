package xyz.nexpid.kirkify.ui

import xyz.nexpid.kirkify.engine.AiBackend
import xyz.nexpid.kirkify.engine.SwapOptions
import java.lang.ref.WeakReference

/** The UI owns both bitmaps. Retain neither after the media selection changes. */
internal class PhotoRenderCache<T : Any> {
    private var entry: Entry<T>? = null

    private class Entry<T : Any>(
        val frame: WeakReference<T>,
        val generation: Int,
        val options: SwapOptions,
        val backend: AiBackend,
        val enhancerReady: Boolean,
        val source: FloatArray,
        val output: WeakReference<T>,
        val count: Int,
    )

    fun clear() { entry = null }

    suspend fun render(
        frame: T,
        generation: Int,
        options: SwapOptions,
        backend: AiBackend,
        enhancerReady: Boolean,
        source: FloatArray,
        compute: suspend () -> Pair<T, Int>,
    ): Pair<T, Int> {
        val old = entry
        if (old != null && old.frame.get() === frame && old.generation == generation &&
            old.options == options && old.backend == backend && old.enhancerReady == enhancerReady &&
            old.source.contentEquals(source)
        ) {
            old.output.get()?.let { return it to old.count }
        }
        val result = compute()
        entry = Entry(WeakReference(frame), generation, options, backend, enhancerReady,
            source.copyOf(), WeakReference(result.first), result.second)
        return result
    }
}
