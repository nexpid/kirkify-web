package xyz.nexpid.kirkify.engine

import kotlin.math.log10

internal data class Quality(val ssim: Double, val psnr: Double)

/** RGB SSIM in non-overlapping 8x8 windows, measured inside the native 128x128 face. */
internal fun cropQuality(reference: IntArray, candidate: IntArray): Quality {
    require(reference.size == 128 * 128 && candidate.size == reference.size)
    val c1 = 2.55 * 2.55
    val c2 = 7.65 * 7.65
    var error = 0.0
    var total = 0.0
    for (row in 0 until 128 step 8) for (col in 0 until 128 step 8) {
        for (shift in 0..16 step 8) {
            var a = 0.0
            var b = 0.0
            var aa = 0.0
            var bb = 0.0
            var ab = 0.0
            for (y in row until row + 8) for (x in col until col + 8) {
                val i = y * 128 + x
                val u = (reference[i] ushr shift) and 255
                val v = (candidate[i] ushr shift) and 255
                a += u
                b += v
                aa += u * u
                bb += v * v
                ab += u * v
                error += (u - v) * (u - v)
            }
            a /= 64
            b /= 64
            total += ((2*a*b+c1) * (2*(ab/64-a*b)+c2)) /
                ((a*a+b*b+c1) * (aa/64-a*a+bb/64-b*b+c2))
        }
    }
    return Quality(total / (16*16*3), 10 * log10(255.0 * 255 * 3 * reference.size / error))
}
