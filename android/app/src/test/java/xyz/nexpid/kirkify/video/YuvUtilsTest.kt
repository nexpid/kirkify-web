package xyz.nexpid.kirkify.video

import org.junit.Assert.*
import org.junit.Test
import java.nio.ByteBuffer

class YuvUtilsTest {
    @Test fun rotatedCropsFromPaddedPlanes() {
        val s = YuvScratch()
        s.ensurePlanes(32, 8, 8)
        s.ensurePixels(6)
        s.uBytes.fill(128.toByte())
        s.vBytes.fill(128.toByte())
        for (i in 0..5) s.yBytes[10 + (i / 3) * 8 + i % 3] = (16 + 32 * i).toByte()
        fun checkRotation(angle: Int, vararg indices: Int) {
            YuvUtils.convertPlanes(s, 3, 2, 2, 1, angle, 8, 1, 4, 1)
            val expected = indices.map { 0xff000000.toInt() or (((1192 * 32 * it) shr 10) * 0x010101) }
            assertArrayEquals(expected.toIntArray(), s.pixels)
        }
        checkRotation(0, 0, 1, 2, 3, 4, 5)
        checkRotation(90, 3, 0, 4, 1, 5, 2)
        checkRotation(180, 5, 4, 3, 2, 1, 0)
        checkRotation(270, 2, 5, 1, 4, 0, 3)
    }

    @Test fun oddLeftCropUsesBothChromaSamples() {
        val s = YuvScratch()
        s.ensurePlanes(4, 4, 4)
        s.ensurePixels(2)
        s.yBytes.fill(100)
        s.uBytes.fill(128.toByte())
        s.vBytes.fill(128.toByte())
        s.vBytes[2] = 240.toByte()
        YuvUtils.convertPlanes(s, 2, 1, 1, 0, 0, 4, 1, 4, 2)
        assertEquals(97, s.pixels[0] shr 16 and 255)
        assertEquals(255, s.pixels[1] shr 16 and 255)
    }

    @Test fun paddedNv12AndI420KeepChromaOrder() {
        val s = YuvScratch()
        s.pixels = IntArray(8) { if (it % 4 < 2) 0xff0000 else 0xff }
        for (semi in listOf(true, false)) {
            val buffer = ByteBuffer.allocate(64)
            assertEquals(36, YuvUtils.encodePixels(s, 4, 2, buffer, semi, 6, 4))
            assertEquals(36, buffer.remaining())
            assertEquals(listOf(82, 82, 41, 41), (0..3).map { buffer[it].toInt() and 255 })
            val offsets = if (semi) listOf(24, 25, 26, 27) else listOf(24, 30, 25, 31)
            assertEquals(listOf(90, 240, 240, 110), offsets.map { buffer[it].toInt() and 255 })
        }
    }

    @Test fun chromaUsesTheWholeBlock() {
        val s = YuvScratch()
        s.pixels = intArrayOf(0xff0000, 0x00ff00, 0x0000ff, 0xffffff)
        val buffer = ByteBuffer.allocate(6)
        YuvUtils.encodePixels(s, 2, 2, buffer, true, 2, 2)
        assertEquals(128, buffer[4].toInt() and 255)
        assertEquals(128, buffer[5].toInt() and 255)
    }

    @Test fun rejectsTruncatedEncoderInputs() {
        val s = YuvScratch()
        s.ensurePixels(4)
        assertThrows(IllegalArgumentException::class.java) {
            YuvUtils.encodePixels(s, 2, 2, ByteBuffer.allocate(5), true, 2, 2)
        }
        assertThrows(IllegalArgumentException::class.java) {
            YuvUtils.encodePixels(s, 1, 2, ByteBuffer.allocate(6), true, 2, 2)
        }
    }
}
