package xyz.nexpid.kirkify.video

import android.graphics.Bitmap
import android.media.Image
import androidx.core.graphics.createBitmap
import java.nio.ByteBuffer

/**
 * Reusable per-stage scratch buffers to eliminate per-frame multi-MB allocations
 * and GC pauses during video decoding and encoding.
 */
class YuvScratch {
    var yBytes: ByteArray = ByteArray(0)
    var uBytes: ByteArray = ByteArray(0)
    var vBytes: ByteArray = ByteArray(0)
    var pixels: IntArray = IntArray(0)
    var yuvOut: ByteArray = ByteArray(0)

    fun ensurePlanes(yLen: Int, uLen: Int, vLen: Int) {
        if (yBytes.size < yLen) yBytes = ByteArray(yLen)
        if (uBytes.size < uLen) uBytes = ByteArray(uLen)
        if (vBytes.size < vLen) vBytes = ByteArray(vLen)
    }

    fun ensurePixels(count: Int): IntArray {
        if (pixels.size < count) pixels = IntArray(count)
        return pixels
    }

    fun ensureYuvOut(size: Int): ByteArray {
        if (yuvOut.size < size) yuvOut = ByteArray(size)
        return yuvOut
    }
}

/**
 * High-speed pure-Kotlin YUV_420_888 <-> ARGB_8888 conversion:
 * - Bulk-copies direct ByteBuffers into reusable ByteArrays (single native memcpy vs millions of JNI gets/puts)
 * - Fuses 0/90/180/270 degree rotation directly into the pixel loop (zero extra rotated Bitmap allocation)
 * - Fast-paths contiguous Y (pixelStride=1) and semi-planar UV (pixelStride=2)
 */
object YuvUtils {

    fun imageToBitmap(
        image: Image,
        rotationDegrees: Int,
        reuseBitmap: Bitmap? = null,
        scratch: YuvScratch = YuvScratch(),
    ): Bitmap {
        val crop = image.cropRect
        val w = crop.width()
        val h = crop.height()
        require(w > 0 && h > 0 && crop.left >= 0 && crop.top >= 0 &&
            crop.right <= image.width && crop.bottom <= image.height) { "Neplatný výřez dekodéru." }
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

        val yLen = yBuf.remaining()
        val uLen = uBuf.remaining()
        val vLen = vBuf.remaining()
        scratch.ensurePlanes(yLen, uLen, vLen)
        val yBytes = scratch.yBytes
        val uBytes = scratch.uBytes
        val vBytes = scratch.vBytes
        yBuf.get(yBytes, 0, yLen)
        uBuf.get(uBytes, 0, uLen)
        vBuf.get(vBytes, 0, vLen)

        val rot = ((rotationDegrees % 360) + 360) % 360
        val outW = if (rot == 90 || rot == 270) h else w
        val outH = if (rot == 90 || rot == 270) w else h
        val pixels = scratch.ensurePixels(w * h)

        convertPlanes(scratch, w, h, crop.left, crop.top, rot, yRowStride, yPixStride, uvRowStride, uvPixStride)

        val bmp = if (
            reuseBitmap != null &&
            reuseBitmap.isMutable &&
            reuseBitmap.width == outW &&
            reuseBitmap.height == outH &&
            reuseBitmap.config == Bitmap.Config.ARGB_8888
        ) {
            reuseBitmap
        } else {
            createBitmap(outW, outH)
        }
        bmp.setPixels(pixels, 0, outW, 0, 0, outW, outH)
        return bmp
    }

    /** Android YUV_420_888 has identical U and V row and pixel strides. */
    internal fun convertPlanes(
        scratch: YuvScratch, w: Int, h: Int, left: Int, top: Int, rot: Int,
        yRowStride: Int, yPixStride: Int, uvRowStride: Int, uvPixStride: Int,
    ) {
        val outW = if (rot == 90 || rot == 270) h else w
        val pixels = scratch.pixels
        val yBytes = scratch.yBytes
        val uBytes = scratch.uBytes
        val vBytes = scratch.vBytes
        // Fast path: standard contiguous Y + 0° rotation
        if (rot == 0 && yPixStride == 1 && left % 2 == 0) {
            for (y in 0 until h) {
                val yRowOff = (y + top) * yRowStride + left * yPixStride
                val uvRowOff = ((y + top) shr 1) * uvRowStride
                var outIdx = y * w
                var x = 0
                while (x < w) {
                    val uvIdx = uvRowOff + ((x + left) shr 1) * uvPixStride
                    val u = (uBytes[uvIdx].toInt() and 0xFF) - 128
                    val v = (vBytes[uvIdx].toInt() and 0xFF) - 128
                    val rDelta = 1634 * v
                    val gDelta = -833 * v - 400 * u
                    val bDelta = 2066 * u

                    // Process 2 horizontal pixels sharing the same (u, v) chroma sample
                    val yy0 = (yBytes[yRowOff + x].toInt() and 0xFF) - 16
                    val y0 = 1192 * (if (yy0 < 0) 0 else yy0)
                    var r0 = (y0 + rDelta) shr 10
                    var g0 = (y0 + gDelta) shr 10
                    var b0 = (y0 + bDelta) shr 10
                    if (r0 < 0) r0 = 0 else if (r0 > 255) r0 = 255
                    if (g0 < 0) g0 = 0 else if (g0 > 255) g0 = 255
                    if (b0 < 0) b0 = 0 else if (b0 > 255) b0 = 255
                    pixels[outIdx++] = (0xFF shl 24) or (r0 shl 16) or (g0 shl 8) or b0

                    if (x + 1 < w) {
                        val yy1 = (yBytes[yRowOff + x + 1].toInt() and 0xFF) - 16
                        val y1 = 1192 * (if (yy1 < 0) 0 else yy1)
                        var r1 = (y1 + rDelta) shr 10
                        var g1 = (y1 + gDelta) shr 10
                        var b1 = (y1 + bDelta) shr 10
                        if (r1 < 0) r1 = 0 else if (r1 > 255) r1 = 255
                        if (g1 < 0) g1 = 0 else if (g1 > 255) g1 = 255
                        if (b1 < 0) b1 = 0 else if (b1 > 255) b1 = 255
                        pixels[outIdx++] = (0xFF shl 24) or (r1 shl 16) or (g1 shl 8) or b1
                    }
                    x += 2
                }
            }
        } else {
            // Fused rotation + arbitrary pixel stride (zero extra Bitmap allocation!)
            for (y in 0 until h) {
                val yRowOff = (y + top) * yRowStride + left * yPixStride
                val uvRowOff = ((y + top) shr 1) * uvRowStride
                for (x in 0 until w) {
                    val yy = (yBytes[yRowOff + x * yPixStride].toInt() and 0xFF) - 16
                    val uvIdx = uvRowOff + ((x + left) shr 1) * uvPixStride
                    val u = (uBytes[uvIdx].toInt() and 0xFF) - 128
                    val v = (vBytes[uvIdx].toInt() and 0xFF) - 128

                    val y1192 = 1192 * (if (yy < 0) 0 else yy)
                    var r = (y1192 + 1634 * v) shr 10
                    var g = (y1192 - 833 * v - 400 * u) shr 10
                    var b = (y1192 + 2066 * u) shr 10
                    if (r < 0) r = 0 else if (r > 255) r = 255
                    if (g < 0) g = 0 else if (g > 255) g = 255
                    if (b < 0) b = 0 else if (b > 255) b = 255

                    val dstIdx = when (rot) {
                        90 -> x * outW + (h - 1 - y)
                        180 -> (h - 1 - y) * outW + (w - 1 - x)
                        270 -> (w - 1 - x) * outW + y
                        else -> y * outW + x
                    }
                    pixels[dstIdx] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
            }
        }

    }

    /**
     * Write ARGB_8888 Bitmap into an encoder input ByteBuffer using NV12 (semi-planar)
     * or I420 (planar) layout via a single bulk native put(), respecting optional encoder
     * row stride & slice height alignment (e.g. Exynos MFC 16px alignment on 1080p).
     */
    fun bitmapToYuvBuffer(
        bitmap: Bitmap,
        dest: ByteBuffer,
        semiPlanar: Boolean,
        scratch: YuvScratch = YuvScratch(),
        rowStride: Int = bitmap.width,
        sliceHeight: Int = bitmap.height,
    ): Int {
        val w = bitmap.width
        val h = bitmap.height
        val pixels = scratch.ensurePixels(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        return encodePixels(scratch, w, h, dest, semiPlanar, rowStride, sliceHeight)
    }

    private fun luma(pixel: Int): Byte {
        val r = (pixel ushr 16) and 255
        val g = (pixel ushr 8) and 255
        val b = pixel and 255
        return (((66 * r + 129 * g + 25 * b + 128) shr 8) + 16).toByte()
    }

    internal fun encodePixels(
        scratch: YuvScratch, w: Int, h: Int, dest: ByteBuffer, semiPlanar: Boolean,
        rowStride: Int, sliceHeight: Int,
    ): Int {
        require(w > 0 && h > 0 && w % 2 == 0 && h % 2 == 0) { "YUV420 vyžaduje sudé rozměry." }
        val stride = rowStride.coerceAtLeast(w)
        val sliceH = sliceHeight.coerceAtLeast(h)
        val yPlaneSize = stride * sliceH
        val uvRowStride = if (semiPlanar) stride else (stride shr 1)
        val uvSliceH = sliceH shr 1
        val total = if (semiPlanar) {
            yPlaneSize + uvRowStride * uvSliceH
        } else {
            yPlaneSize + uvRowStride * uvSliceH * 2
        }

        require(total in 1..dest.capacity()) { "Enkodér neposkytl dost místa pro celý snímek." }
        val pixels = scratch.pixels
        val out = scratch.ensureYuvOut(total)

        val vStart = yPlaneSize + uvRowStride * uvSliceH

        var row = 0
        while (row < h) {
            val srcRow0 = row * w
            val dstRow0 = row * stride
            val srcRow1 = srcRow0 + w
            val dstRow1 = dstRow0 + stride
            val uvOffset = (row shr 1) * uvRowStride
            var uPos = yPlaneSize + uvOffset
            var vPos = if (semiPlanar) uPos + 1 else vStart + uvOffset
            val uvStep = if (semiPlanar) 2 else 1

            var col = 0
            while (col < w) {
                val p0 = pixels[srcRow0 + col]
                val p1 = pixels[srcRow0 + col + 1]
                val p2 = pixels[srcRow1 + col]
                val p3 = pixels[srcRow1 + col + 1]
                out[dstRow0 + col] = luma(p0)
                out[dstRow0 + col + 1] = luma(p1)
                out[dstRow1 + col] = luma(p2)
                out[dstRow1 + col + 1] = luma(p3)

                // Average each 2x2 chroma block without channel carry or per-pixel branches.
                val rb = (p0 and 0xff00ff) + (p1 and 0xff00ff) + (p2 and 0xff00ff) + (p3 and 0xff00ff)
                val r = rb ushr 16
                val g = ((p0 and 0xff00) + (p1 and 0xff00) + (p2 and 0xff00) + (p3 and 0xff00)) ushr 8
                val b = rb and 0xffff
                out[uPos] = (((-38 * r - 74 * g + 112 * b + 512) shr 10) + 128).toByte()
                out[vPos] = (((112 * r - 94 * g - 18 * b + 512) shr 10) + 128).toByte()
                uPos += uvStep
                vPos += uvStep
                col += 2
            }
            row += 2
        }

        dest.clear()
        dest.put(out, 0, total)
        dest.flip()
        return total
    }
}
