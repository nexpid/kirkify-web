package xyz.nexpid.kirkify.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure-Kotlin 2D geometry, face alignment, soft-mask blending, Lab color matching,
 * unsharp mask, and IEEE-754 FP16 <-> FP32 conversion (zero OpenCV dependency).
 */
object FaceMath {

    /** InsightFace ArcFace 112x112 5-point template. */
    val ARCFACE_112 = arrayOf(
        floatArrayOf(38.2946f, 51.6963f),
        floatArrayOf(73.5318f, 51.5014f),
        floatArrayOf(56.0252f, 71.7366f),
        floatArrayOf(41.5493f, 92.3655f),
        floatArrayOf(70.7299f, 92.2041f),
    )

    /** INSwapper 128x128 5-point template (ArcFace + 8px X shift / scaled to 128). */
    val INSWAPPER_128 = arrayOf(
        floatArrayOf(46.2946f, 51.6963f),
        floatArrayOf(81.5318f, 51.5014f),
        floatArrayOf(64.0252f, 71.7366f),
        floatArrayOf(49.5493f, 92.3655f),
        floatArrayOf(78.7299f, 92.2041f),
    )

    /** FFHQ 512x512 5-point template matching GFPGAN 1.4. */
    val FFHQ_512 = arrayOf(
        floatArrayOf(192.98138f, 239.94708f),
        floatArrayOf(318.90277f, 240.19360f),
        floatArrayOf(256.63416f, 314.01935f),
        floatArrayOf(201.26117f, 371.41043f),
        floatArrayOf(313.08905f, 371.15118f),
    )

    /** Safe Float/Double -> [0..255] byte conversion immune to NaN/Inf. */
    fun toByteChannel(v: Float): Int = when {
        v.isNaN() || v <= 0f -> 0
        v >= 255f -> 255
        else -> v.roundToInt()
    }

    fun toByteChannel(v: Double): Int = when {
        v.isNaN() || v <= 0.0 -> 0
        v >= 255.0 -> 255
        else -> v.roundToInt()
    }

    /**
     * Exact closed-form 2D similarity transform (Umeyama without reflection) mapping src -> dst.
     * Returns Android Matrix with [a, -b, tx; b, a, ty; 0, 0, 1].
     */
    fun estimateSimilarityMatrix(
        src: Array<FloatArray>,
        dst: Array<FloatArray>,
    ): Matrix {
        val n = src.size
        var srcMeanX = 0.0
        var srcMeanY = 0.0
        var dstMeanX = 0.0
        var dstMeanY = 0.0
        for (i in 0 until n) {
            srcMeanX += src[i][0]
            srcMeanY += src[i][1]
            dstMeanX += dst[i][0]
            dstMeanY += dst[i][1]
        }
        srcMeanX /= n
        srcMeanY /= n
        dstMeanX /= n
        dstMeanY /= n

        var numA = 0.0
        var numB = 0.0
        var den = 0.0
        for (i in 0 until n) {
            val sx = src[i][0] - srcMeanX
            val sy = src[i][1] - srcMeanY
            val dx = dst[i][0] - dstMeanX
            val dy = dst[i][1] - dstMeanY
            numA += sx * dx + sy * dy
            numB += sx * dy - sy * dx
            den += sx * sx + sy * sy
        }

        val safeDen = if (den < 1e-8) 1e-8 else den
        val a = numA / safeDen
        val b = numB / safeDen
        val tx = dstMeanX - (a * srcMeanX - b * srcMeanY)
        val ty = dstMeanY - (b * srcMeanX + a * srcMeanY)

        val m = Matrix()
        m.setValues(
            floatArrayOf(
                a.toFloat(), (-b).toFloat(), tx.toFloat(),
                b.toFloat(), a.toFloat(), ty.toFloat(),
                0f, 0f, 1f,
            )
        )
        return m
    }

    private val maskCache = ConcurrentHashMap<Long, FloatArray>()
    private val warpPaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
    private val pasteCropBuf = ThreadLocal<IntArray>()
    private val pasteRoiBuf = ThreadLocal<IntArray>()

    /** Warp source bitmap into an aligned square crop of [size]x[size], optionally reusing [reuseBitmap]. */
    fun warpFace(src: Bitmap, matrix: Matrix, size: Int, reuseBitmap: Bitmap? = null): Bitmap {
        val out = if (
            reuseBitmap != null &&
            reuseBitmap.isMutable &&
            reuseBitmap.width == size &&
            reuseBitmap.height == size &&
            reuseBitmap.config == Bitmap.Config.ARGB_8888
        ) {
            reuseBitmap
        } else {
            Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        }
        val canvas = Canvas(out)
        canvas.drawColor(Color.BLACK)
        canvas.drawBitmap(src, matrix, warpPaint)
        return out
    }

    /** Build (cached) smooth feathered elliptical alpha mask in [0..1] for seamless paste-back. */
    fun createFeatheredMask(size: Int, feather: Float): FloatArray {
        val featherMilli = (feather.coerceIn(0.03f, 0.42f) * 1000f).roundToInt()
        val key = (size.toLong() shl 32) or (featherMilli.toLong() and 0xFFFFFFFFL)
        maskCache[key]?.let { return it }

        val mask = FloatArray(size * size)
        val center = size / 2f
        val f = featherMilli / 1000f
        val inner = (0.5f - f).coerceAtLeast(0.08f)
        val outer = 0.495f
        val span = (outer - inner).coerceAtLeast(0.04f)
        val invSize = 1f / size
        val invSpan = 1f / span

        for (y in 0 until size) {
            val dy = (y + 0.5f - center) * invSize
            val dySq = dy * dy
            val rowOff = y * size
            for (x in 0 until size) {
                val dx = (x + 0.5f - center) * invSize
                val r = sqrt(dx * dx + dySq)
                var t = (outer - r) * invSpan
                if (t < 0f) t = 0f else if (t > 1f) t = 1f
                // Smoothstep curve removes visible ring edges
                mask[rowOff + x] = t * t * (3f - 2f * t)
            }
        }
        if (maskCache.size > 32) maskCache.clear()
        maskCache[key] = mask
        return mask
    }

    /**
     * Paste an aligned [crop] bitmap back onto [target] using inverse of [forwardMatrix]
     * and bilinear sampling with a smooth feathered alpha mask.
     */
    fun pasteBackSoft(
        target: Bitmap,
        crop: Bitmap,
        forwardMatrix: Matrix,
        feather: Float = 0.15f,
    ): Bitmap {
        val w = target.width
        val h = target.height
        val size = crop.width
        val inv = Matrix()
        if (!forwardMatrix.invert(inv)) return target

        // Project crop corners to limit pixel work to the face bounding region
        val corners = floatArrayOf(
            0f, 0f,
            size.toFloat(), 0f,
            size.toFloat(), size.toFloat(),
            0f, size.toFloat(),
        )
        inv.mapPoints(corners)
        var minX = w
        var minY = h
        var maxX = 0
        var maxY = 0
        for (i in 0 until 4) {
            val px = corners[i * 2]
            val py = corners[i * 2 + 1]
            minX = min(minX, px.toInt() - 2)
            minY = min(minY, py.toInt() - 2)
            maxX = max(maxX, px.toInt() + 2)
            maxY = max(maxY, py.toInt() + 2)
        }
        minX = minX.coerceIn(0, w - 1)
        minY = minY.coerceIn(0, h - 1)
        maxX = maxX.coerceIn(0, w - 1)
        maxY = maxY.coerceIn(0, h - 1)

        val roiW = maxX - minX + 1
        val roiH = maxY - minY + 1
        if (roiW <= 1 || roiH <= 1) return target

        val cropSize = size * size
        val cropPixels = pasteCropBuf.get()?.takeIf { it.size >= cropSize }
            ?: IntArray(cropSize).also { pasteCropBuf.set(it) }
        crop.getPixels(cropPixels, 0, size, 0, 0, size, size)
        val mask = createFeatheredMask(size, feather)

        val out = if (target.isMutable && target.config == Bitmap.Config.ARGB_8888) {
            target
        } else {
            target.copy(Bitmap.Config.ARGB_8888, true)
        }
        val roiSize = roiW * roiH
        val roiPixels = pasteRoiBuf.get()?.takeIf { it.size >= roiSize }
            ?: IntArray(roiSize).also { pasteRoiBuf.set(it) }
        out.getPixels(roiPixels, 0, roiW, minX, minY, roiW, roiH)

        val mVals = FloatArray(9)
        forwardMatrix.getValues(mVals)
        val a = mVals[Matrix.MSCALE_X]
        val b = mVals[Matrix.MSKEW_X]
        val tx = mVals[Matrix.MTRANS_X]
        val ty = mVals[Matrix.MTRANS_Y]
        val c = mVals[Matrix.MSKEW_Y]
        val d = mVals[Matrix.MSCALE_Y]

        val maxIdx = size - 1
        for (ry in 0 until roiH) {
            val y = minY + ry
            var idx = ry * roiW
            for (rx in 0 until roiW) {
                val x = minX + rx
                val sx = a * x + b * y + tx
                val sy = c * x + d * y + ty
                if (sx >= 0f && sx < maxIdx && sy >= 0f && sy < maxIdx) {
                    val x0 = sx.toInt()
                    val y0 = sy.toInt()
                    val fx = sx - x0
                    val fy = sy - y0
                    val w00 = (1f - fx) * (1f - fy)
                    val w10 = fx * (1f - fy)
                    val w01 = (1f - fx) * fy
                    val w11 = fx * fy

                    val i00 = y0 * size + x0
                    val i10 = i00 + 1
                    val i01 = i00 + size
                    val i11 = i01 + 1

                    var alpha =
                        mask[i00] * w00 + mask[i10] * w10 + mask[i01] * w01 + mask[i11] * w11
                    if (alpha > 0.004f) {
                        if (alpha > 1f) alpha = 1f
                        val p00 = cropPixels[i00]
                        val p10 = cropPixels[i10]
                        val p01 = cropPixels[i01]
                        val p11 = cropPixels[i11]

                        val sr = ((p00 shr 16) and 0xFF) * w00 +
                            ((p10 shr 16) and 0xFF) * w10 +
                            ((p01 shr 16) and 0xFF) * w01 +
                            ((p11 shr 16) and 0xFF) * w11
                        val sg = ((p00 shr 8) and 0xFF) * w00 +
                            ((p10 shr 8) and 0xFF) * w10 +
                            ((p01 shr 8) and 0xFF) * w01 +
                            ((p11 shr 8) and 0xFF) * w11
                        val sb = (p00 and 0xFF) * w00 +
                            (p10 and 0xFF) * w10 +
                            (p01 and 0xFF) * w01 +
                            (p11 and 0xFF) * w11

                        val orig = roiPixels[idx]
                        val invA = 1f - alpha
                        var nr = (sr * alpha + ((orig shr 16) and 0xFF) * invA + 0.5f).toInt()
                        var ng = (sg * alpha + ((orig shr 8) and 0xFF) * invA + 0.5f).toInt()
                        var nb = (sb * alpha + (orig and 0xFF) * invA + 0.5f).toInt()
                        if (nr < 0) nr = 0 else if (nr > 255) nr = 255
                        if (ng < 0) ng = 0 else if (ng > 255) ng = 255
                        if (nb < 0) nb = 0 else if (nb > 255) nb = 255
                        roiPixels[idx] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
                    }
                }
                idx++
            }
        }
        out.setPixels(roiPixels, 0, roiW, minX, minY, roiW, roiH)
        return out
    }

    /** Feather at 128px, then let Android scale and composite the premultiplied crop. */
    fun pasteVideoCrop(target: Bitmap, crop: Bitmap, pixels: IntArray, forward: Matrix, feather: Float) {
        val inverse = Matrix()
        if (!forward.invert(inverse)) return
        val size = crop.width
        val mask = createFeatheredMask(size, feather)
        for (i in mask.indices) {
            val alpha = (mask[i] * 255f + 0.5f).toInt()
            pixels[i] = (pixels[i] and 0xffffff) or (alpha shl 24)
        }
        crop.setPixels(pixels, 0, size, 0, 0, size, size)
        Canvas(target).drawBitmap(crop, inverse, warpPaint)
    }

    /** Adjust the reusable output pixels in place before uploading them to the bitmap. */
    fun matchCropColor(sPx: IntArray, rPx: IntArray, size: Int, strength: Float = 0.5f) {
        val n = size * size

        var srM = 0.0; var sgM = 0.0; var sbM = 0.0
        var rrM = 0.0; var rgM = 0.0; var rbM = 0.0
        // Sample center ellipse (avoid background corners)
        val c = size * 0.5f
        val rad = size * 0.36f
        val radSq = rad * rad
        var count = 0
        for (y in 0 until size) {
            val dy = y - c
            for (x in 0 until size) {
                val dx = x - c
                if (dx * dx + dy * dy <= radSq) {
                    val sp = sPx[y * size + x]
                    val rp = rPx[y * size + x]
                    srM += (sp shr 16) and 0xFF; sgM += (sp shr 8) and 0xFF; sbM += sp and 0xFF
                    rrM += (rp shr 16) and 0xFF; rgM += (rp shr 8) and 0xFF; rbM += rp and 0xFF
                    count++
                }
            }
        }
        if (count < 16) return
        srM /= count; sgM /= count; sbM /= count
        rrM /= count; rgM /= count; rbM /= count

        var srV = 0.0; var sgV = 0.0; var sbV = 0.0
        var rrV = 0.0; var rgV = 0.0; var rbV = 0.0
        for (y in 0 until size) {
            val dy = y - c
            val dySq = dy * dy
            val rowOff = y * size
            for (x in 0 until size) {
                val dx = x - c
                if (dx * dx + dySq <= radSq) {
                    val sp = sPx[rowOff + x]
                    val rp = rPx[rowOff + x]
                    val dsr = ((sp shr 16) and 0xFF) - srM
                    val dsg = ((sp shr 8) and 0xFF) - sgM
                    val dsb = (sp and 0xFF) - sbM
                    val drr = ((rp shr 16) and 0xFF) - rrM
                    val drg = ((rp shr 8) and 0xFF) - rgM
                    val drb = (rp and 0xFF) - rbM
                    srV += dsr * dsr
                    sgV += dsg * dsg
                    sbV += dsb * dsb
                    rrV += drr * drr
                    rgV += drg * drg
                    rbV += drb * drb
                }
            }
        }
        val rRatio = (sqrt(rrV / count) / (sqrt(srV / count) + 1e-3)).coerceIn(0.78, 1.28)
        val gRatio = (sqrt(rgV / count) / (sqrt(sgV / count) + 1e-3)).coerceIn(0.78, 1.28)
        val bRatio = (sqrt(rbV / count) / (sqrt(sbV / count) + 1e-3)).coerceIn(0.78, 1.28)

        val inv = 1.0 - strength
        for (i in 0 until n) {
            val p = sPx[i]
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF
            val mr = (r - srM) * rRatio + rrM
            val mg = (g - sgM) * gRatio + rgM
            val mb = (b - sbM) * bRatio + rbM
            var nr = (r * inv + mr * strength + 0.5).toInt()
            var ng = (g * inv + mg * strength + 0.5).toInt()
            var nb = (b * inv + mb * strength + 0.5).toInt()
            if (nr < 0) nr = 0 else if (nr > 255) nr = 255
            if (ng < 0) ng = 0 else if (ng > 255) ng = 255
            if (nb < 0) nb = 0 else if (nb > 255) nb = 255
            sPx[i] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
        }
    }

    /** Fast box-blur-based unsharp mask for Ultra HD crispness on 512x512 face crops. */
    fun sharpenCrop(src: Bitmap, amount: Float = 0.25f): Bitmap {
        val w = src.width
        val h = src.height
        val pixels = IntArray(w * h)
        src.getPixels(pixels, 0, w, 0, 0, w, h)
        val out = IntArray(w * h)
        for (y in 0 until h) {
            val ym = max(0, y - 1)
            val yp = min(h - 1, y + 1)
            for (x in 0 until w) {
                val xm = max(0, x - 1)
                val xp = min(w - 1, x + 1)
                val c = pixels[y * w + x]
                val p1 = pixels[ym * w + x]
                val p2 = pixels[yp * w + x]
                val p3 = pixels[y * w + xm]
                val p4 = pixels[y * w + xp]
                val rAvg = (((p1 shr 16) and 0xFF) + ((p2 shr 16) and 0xFF) + ((p3 shr 16) and 0xFF) + ((p4 shr 16) and 0xFF)) * 0.25f
                val gAvg = (((p1 shr 8) and 0xFF) + ((p2 shr 8) and 0xFF) + ((p3 shr 8) and 0xFF) + ((p4 shr 8) and 0xFF)) * 0.25f
                val bAvg = ((p1 and 0xFF) + (p2 and 0xFF) + (p3 and 0xFF) + (p4 and 0xFF)) * 0.25f

                val cr = (c shr 16) and 0xFF
                val cg = (c shr 8) and 0xFF
                val cb = c and 0xFF
                val nr = toByteChannel(cr + (cr - rAvg) * amount)
                val ng = toByteChannel(cg + (cg - gAvg) * amount)
                val nb = toByteChannel(cb + (cb - bAvg) * amount)
                out[y * w + x] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
            }
        }
        val res = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        res.setPixels(out, 0, w, 0, 0, w, h)
        return res
    }

    /** Linear blend of two identically sized bitmaps. */
    fun blendBitmaps(enhanced: Bitmap, base: Bitmap, alpha: Float): Bitmap {
        val a = alpha.coerceIn(0f, 1f)
        if (a <= 0.001f) return base
        if (a >= 0.999f) return enhanced
        val w = base.width
        val h = base.height
        val ePx = IntArray(w * h)
        val bPx = IntArray(w * h)
        enhanced.getPixels(ePx, 0, w, 0, 0, w, h)
        base.getPixels(bPx, 0, w, 0, 0, w, h)
        val inv = 1f - a
        for (i in ePx.indices) {
            val ep = ePx[i]
            val bp = bPx[i]
            val nr = toByteChannel(((ep shr 16) and 0xFF) * a + ((bp shr 16) and 0xFF) * inv)
            val ng = toByteChannel(((ep shr 8) and 0xFF) * a + ((bp shr 8) and 0xFF) * inv)
            val nb = toByteChannel((ep and 0xFF) * a + (bp and 0xFF) * inv)
            ePx[i] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
        }
        val out = if (enhanced.isMutable && enhanced.config == Bitmap.Config.ARGB_8888) {
            enhanced
        } else {
            Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        }
        out.setPixels(ePx, 0, w, 0, 0, w, h)
        return out
    }

    fun cropThumbnail(src: Bitmap, bbox: FloatArray, size: Int = 128): Bitmap {
        val w = src.width
        val h = src.height
        val bw = bbox[2] - bbox[0]
        val bh = bbox[3] - bbox[1]
        val padX = bw * 0.25f
        val padY = bh * 0.25f
        val x1 = (bbox[0] - padX).toInt().coerceIn(0, w - 1)
        val y1 = (bbox[1] - padY).toInt().coerceIn(0, h - 1)
        val x2 = (bbox[2] + padX).toInt().coerceIn(x1 + 1, w)
        val y2 = (bbox[3] + padY).toInt().coerceIn(y1 + 1, h)
        val sub = Bitmap.createBitmap(src, x1, y1, x2 - x1, y2 - y1)
        return Bitmap.createScaledBitmap(sub, size, size, true)
    }

    fun l2Normalize(vec: FloatArray): FloatArray {
        var sumSq = 0.0
        for (v in vec) sumSq += v * v
        val norm = sqrt(sumSq).toFloat()
        if (norm < 1e-6f) return vec
        return FloatArray(vec.size) { vec[it] / norm }
    }

    fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        var dot = 0f
        val len = min(a.size, b.size)
        for (i in 0 until len) dot += a[i] * b[i]
        return dot
    }

    fun averageEmbeddings(list: List<FloatArray>): FloatArray {
        if (list.isEmpty()) return FloatArray(512)
        if (list.size == 1) return l2Normalize(list[0].copyOf())
        val dim = list[0].size
        val avg = FloatArray(dim)
        for (v in list) {
            val n = l2Normalize(v)
            for (i in 0 until dim) avg[i] += n[i]
        }
        return l2Normalize(avg)
    }

    /** Convert IEEE-754 Float32 to Float16 bits (round-to-nearest-even). */
    fun floatToHalf(value: Float): Short {
        val bits = java.lang.Float.floatToRawIntBits(value)
        val sign = (bits ushr 16) and 0x8000
        var valBits = bits and 0x7FFFFFFF
        if (valBits >= 0x47800000) { // Inf / NaN / overflow
            return if (valBits >= 0x7F800000) {
                (sign or 0x7C00 or if ((valBits and 0x007FFFFF) != 0) 0x0200 else 0).toShort()
            } else {
                (sign or 0x7BFF).toShort()
            }
        }
        if (valBits >= 0x38800000) { // Normalized half
            valBits += 0x00001000
            return (sign or (((valBits - 0x38000000) ushr 13))).toShort()
        }
        if (valBits < 0x33000000) { // Underflow to signed zero
            return sign.toShort()
        }
        // Subnormal
        val shift = 113 - (valBits ushr 23)
        val mant = (valBits and 0x007FFFFF) or 0x00800000
        return (sign or ((mant + (1 shl (shift - 1))) ushr shift)).toShort()
    }

    /** Convert IEEE-754 Float16 bits to Float32. */
    fun halfToFloat(h: Short): Float {
        val bits = h.toInt() and 0xFFFF
        val sign = (bits and 0x8000) shl 16
        val exp = (bits ushr 10) and 0x1F
        val mant = bits and 0x03FF
        val outBits = when (exp) {
            0 -> {
                if (mant == 0) {
                    sign
                } else {
                    var e = 0
                    var m = mant
                    while ((m and 0x0400) == 0) {
                        m = m shl 1
                        e++
                    }
                    m = m and 0x03FF
                    sign or ((113 - e) shl 23) or (m shl 13)
                }
            }
            31 -> sign or 0x7F800000 or (mant shl 13)
            else -> sign or ((exp + 112) shl 23) or (mant shl 13)
        }
        return java.lang.Float.intBitsToFloat(outBits)
    }

    @Suppress("unused")
    private fun suppressUnused() = abs(cos(0.0) + sin(0.0) + exp(0.0) + atan2(0.0, 1.0) + PI + Color.BLACK)
}
