package xyz.nexpid.kirkify.data

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** Decode at the closest power of two that still supplies the requested resolution. */
internal fun sampleSize(width: Int, height: Int, maxDim: Int): Int {
    require(maxDim > 0)
    val ratio = maxOf(width, height) / maxDim
    return Integer.highestOneBit(ratio.coerceAtLeast(1))
}

internal fun decodeSource(context: Context, item: SourceFaceItem, maxDim: Int): Bitmap? {
    fun decode(options: BitmapFactory.Options): Bitmap? = when {
        item.assetPath != null -> context.assets.open(item.assetPath).use {
            BitmapFactory.decodeStream(it, null, options)
        }
        item.filePath != null -> BitmapFactory.decodeFile(item.filePath, options)
        else -> null
    }
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    decode(bounds)
    if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null
    val opts = BitmapFactory.Options().apply {
        inSampleSize = sampleSize(bounds.outWidth, bounds.outHeight, maxDim)
    }
    return decode(opts)?.let { MediaRepository.scaleDownIfNeeded(it, maxDim) }
}

// Bound peak memory when opening the library or scrolling through many large photos.
private val thumbnailDispatcher = Dispatchers.IO.limitedParallelism(2)

internal suspend fun loadThumbnail(context: Context, item: SourceFaceItem): Bitmap? =
    withContext(thumbnailDispatcher) {
        ThumbnailCache.get(item.id) ?: runCatching { decodeSource(context, item, 360) }
            .getOrNull()?.also { ThumbnailCache.put(item.id, it) }
    }
