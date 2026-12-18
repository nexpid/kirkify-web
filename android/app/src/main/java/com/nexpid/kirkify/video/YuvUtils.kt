package com.nexpid.kirkify.video

import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.Image
import java.nio.ByteBuffer

/**
 * Pure-Kotlin YUV_420_888 <-> ARGB_8888 Bitmap conversion supporting arbitrary
 * row/pixel strides, NV12/NV21/I420 encoder buffer layouts, and rotation.
 */
object YuvUtils {

    fun imageToBitmap(image: Image, rotationDegrees: Int): Bitmap {
        val w = image.width
        val h = image.height
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer
        val yRowStride = yPlane.rowStride
        val yPixStride = yPlane.pixelStride
        val uvRowStride = uPlane.rowStride
        val uvPixStride = uPlane.pixelStride

        val pixels = IntArray(w * h)
        for (y in 0 until h) {
            val yRowOff = y * yRowStride
            val uvRowOff = (y shr 1) * uvRowStride
            var outIdx = y * w
            for (x in 0 until w) {
                val yy = (yBuf.get(yRowOff + x * yPixStride).toInt() and 0xFF) - 16
                val uvIdx = uvRowOff + (x shr 1) * uvPixStride
                val u = (uBuf.get(uvIdx).toInt() and 0xFF) - 128
                val v = (vBuf.get(uvIdx).toInt() and 0xFF) - 128

                val y1192 = 1192 * (if (yy < 0) 0 else yy)
                var r = y1192 + 1634 * v
                var g = y1192 - 833 * v - 400 * u
                var b = y1192 + 2066 * u

                r = (r shr 10).coerceIn(0, 255)
                g = (g shr 10).coerceIn(0, 255)
                b = (b shr 10).coerceIn(0, 255)

                pixels[outIdx++] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        bmp.setPixels(pixels, 0, w, 0, 0, w, h)
        if (rotationDegrees == 0) return bmp
        val m = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
    }

    /**
     * Write ARGB_8888 Bitmap into an encoder input ByteBuffer using NV12 (semi-planar)
     * or I420 (planar) layout. Returns total bytes written.
     */
    fun bitmapToYuvBuffer(
        bitmap: Bitmap,
        dest: ByteBuffer,
        semiPlanar: Boolean,
    ): Int {
        val w = bitmap.width
        val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)

        dest.clear()
        val ySize = w * h
        val uvPlaneOffset = ySize
        val halfW = w / 2

        // Write Y plane
        for (i in 0 until ySize) {
            val p = pixels[i]
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF
            val y = ((66 * r + 129 * g + 25 * b + 128) shr 8) + 16
            dest.put(i, y.coerceIn(0, 255).toByte())
        }

        // Write U/V planes
        var uIdx = 0
        val vStart = uvPlaneOffset + (w * h) / 4
        for (row in 0 until h step 2) {
            val rowOff = row * w
            for (col in 0 until w step 2) {
                val p = pixels[rowOff + col]
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                val u = (((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128).coerceIn(0, 255).toByte()
                val v = (((112 * r - 94 * g - 18 * b + 128) shr 8) + 128).coerceIn(0, 255).toByte()
                if (semiPlanar) {
                    val off = uvPlaneOffset + uIdx * 2
                    dest.put(off, u)
                    dest.put(off + 1, v)
                } else {
                    dest.put(uvPlaneOffset + uIdx, u)
                    dest.put(vStart + uIdx, v)
                }
                uIdx++
            }
        }
        val total = ySize + halfW * (h / 2) * 2
        dest.position(0)
        dest.limit(total)
        return total
    }
}
