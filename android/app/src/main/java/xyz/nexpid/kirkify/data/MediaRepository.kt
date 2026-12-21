package xyz.nexpid.kirkify.data

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.provider.OpenableColumns
import android.util.LruCache
import androidx.core.content.FileProvider
import androidx.exifinterface.media.ExifInterface
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import androidx.core.graphics.scale
import kotlin.math.max
import kotlin.math.roundToInt

data class VideoInfo(
    val width: Int,
    val height: Int,
    val durationMs: Long,
    val frameRate: Float,
    val rotation: Int,
)

object ThumbnailCache {
    private val cache = object : LruCache<String, Bitmap>(24 * 1024) {
        override fun sizeOf(key: String, value: Bitmap): Int = value.byteCount / 1024
    }

    fun get(key: String): Bitmap? = cache.get(key)

    fun put(key: String, bmp: Bitmap) {
        cache.put(key, bmp)
    }

    fun remove(prefix: String) {
        cache.snapshot().keys.filter { it.startsWith(prefix) }.forEach { cache.remove(it) }
    }
}

object MediaRepository {

    fun getDisplayName(context: Context, uri: Uri): String {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) {
                val name = c.getString(0)
                if (!name.isNullOrBlank()) return name
            }
        }
        return uri.lastPathSegment ?: "media"
    }

    fun isVideoUri(context: Context, uri: Uri): Boolean {
        val mime = context.contentResolver.getType(uri) ?: ""
        if (mime.startsWith("video/")) return true
        val lower = uri.toString().lowercase()
        return lower.endsWith(".mp4") || lower.endsWith(".mov") || lower.endsWith(".mkv") || lower.endsWith(".webm")
    }

    fun decodeBitmapFromUri(context: Context, uri: Uri, maxDim: Int = 1920): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null

        var sample = 1
        while (max(bounds.outWidth / sample, bounds.outHeight / sample) > maxDim * 1.5f) {
            sample *= 2
        }
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val raw = context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, opts)
        } ?: return null

        // Respect EXIF rotation
        val rotated = applyExifRotation(context, uri, raw)
        return scaleDownIfNeeded(rotated, maxDim)
    }

    private fun applyExifRotation(context: Context, uri: Uri, bmp: Bitmap): Bitmap {
        val orientation = runCatching {
            context.contentResolver.openInputStream(uri)?.use {
                ExifInterface(it).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL,
                )
            } ?: ExifInterface.ORIENTATION_NORMAL
        }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)

        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.preScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.preScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.setScale(1f, -1f)
                matrix.postRotate(90f)
            }
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.setScale(-1f, 1f)
                matrix.postRotate(90f)
            }
            else -> return bmp
        }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, matrix, true)
    }

    fun scaleDownIfNeeded(bmp: Bitmap, maxDim: Int): Bitmap {
        val longest = max(bmp.width, bmp.height)
        if (longest <= maxDim) return bmp
        val scale = maxDim.toFloat() / longest.toFloat()
        val nw = (bmp.width * scale).roundToInt().coerceAtLeast(1)
        val nh = (bmp.height * scale).roundToInt().coerceAtLeast(1)
        return bmp.scale(nw, nh)
    }

    private inline fun <T> withVideo(context: Context, uri: Uri, read: (MediaMetadataRetriever) -> T): T {
        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(context, uri)
            return read(retriever)
        } finally {
            runCatching { retriever.release() }
        }
    }

    fun openVideo(context: Context, uri: Uri): Pair<VideoInfo, Bitmap?> =
        withVideo(context, uri) { retriever ->
            val w = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: 0
            val h = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: 0
            val dur = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
            val rot = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
            val fps = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_CAPTURE_FRAMERATE)?.toFloatOrNull() ?: 30f
            val (effW, effH) = if (rot == 90 || rot == 270) h to w else w to h
            VideoInfo(effW, effH, dur, fps.coerceIn(1f, 120f), rot) to readFrame(retriever, 0)
        }

    fun extractVideoFrame(context: Context, uri: Uri, timeMs: Long): Bitmap? =
        withVideo(context, uri) { readFrame(it, timeMs) }

    private fun readFrame(retriever: MediaMetadataRetriever, timeMs: Long): Bitmap? {
        val maxDim = 1280
        val timeUs = timeMs * 1000L
        val option = if (timeMs == 0L) MediaMetadataRetriever.OPTION_CLOSEST_SYNC else MediaMetadataRetriever.OPTION_CLOSEST
        val scaled = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
            runCatching { retriever.getScaledFrameAtTime(timeUs, option, maxDim, maxDim) }.getOrNull()
        } else null
        val raw = scaled ?: retriever.getFrameAtTime(timeUs, option)
            ?: retriever.getFrameAtTime(0L) ?: return null
        val frame = scaleDownIfNeeded(raw, maxDim)
        return if (frame.config == Bitmap.Config.ARGB_8888) frame else frame.copy(Bitmap.Config.ARGB_8888, false)
    }

    suspend fun savePngToGallery(context: Context, png: File, baseName: String): Uri =
        saveToGallery(context, png, baseName, video = false)

    suspend fun saveVideoFileToGallery(context: Context, videoFile: File, baseName: String): Uri =
        saveToGallery(context, videoFile, baseName, video = true)

    private suspend fun saveToGallery(context: Context, file: File, baseName: String, video: Boolean): Uri =
        withContext(Dispatchers.IO) {
            val size = file.length()
            check(size > 0) { "Prázdný výstup." }
            val resolver = context.contentResolver
            val collection = if (video) MediaStore.Video.Media.EXTERNAL_CONTENT_URI else MediaStore.Images.Media.EXTERNAL_CONTENT_URI
            val folder = if (video) Environment.DIRECTORY_MOVIES else Environment.DIRECTORY_PICTURES
            val ext = if (video) "mp4" else "png"
            val name = baseName.substringAfterLast('/').substringBeforeLast('.').take(100)
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, "${name}_kirkified_${System.currentTimeMillis()}.$ext")
                put(MediaStore.MediaColumns.MIME_TYPE, if (video) "video/mp4" else "image/png")
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    put(MediaStore.MediaColumns.RELATIVE_PATH, "$folder/Kirkify")
                    put(MediaStore.MediaColumns.IS_PENDING, 1)
                }
            }
            val uri = resolver.insert(collection, values) ?: error("Nelze zapisovat do galerie.")
            try {
                val job = currentCoroutineContext()
                resolver.openOutputStream(uri)?.use { out ->
                    file.inputStream().use { input ->
                        val buffer = ByteArray(128 * 1024)
                        var written = 0L
                        while (true) {
                            job.ensureActive()
                            val n = input.read(buffer)
                            if (n < 0) break
                            out.write(buffer, 0, n)
                            written += n
                        }
                        check(written == size) { "Neúplný výstup." }
                    }
                } ?: error("Nelze otevřít výstup v galerii.")
                job.ensureActive()
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    values.clear()
                    values.put(MediaStore.MediaColumns.IS_PENDING, 0)
                    check(resolver.update(uri, values, null, null) > 0) { "Zveřejnění v galerii selhalo." }
                }
                uri
            } catch (failure: Throwable) {
                runCatching { resolver.delete(uri, null, null) }
                throw failure
            }
        }

    fun writeBitmapToCache(context: Context, bitmap: Bitmap, name: String = "preview.png"): File {
        val dir = File(context.cacheDir, "outputs").apply { mkdirs() }
        val file = File(dir, name)
        file.outputStream().buffered(128 * 1024).use {
            check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)) { "Uložení PNG selhalo." }
        }
        return file
    }

    fun shareFile(context: Context, file: File, mimeType: String) {
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = mimeType
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        val chooser = Intent.createChooser(intent, "Sdílet Kirkify výsledek").apply {
            if (context !is android.app.Activity) {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
        }
        context.startActivity(chooser)
    }
}
