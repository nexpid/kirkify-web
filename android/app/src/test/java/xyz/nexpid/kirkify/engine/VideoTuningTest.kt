package xyz.nexpid.kirkify.engine

import org.junit.Assert.*
import org.junit.Test
import xyz.nexpid.kirkify.data.AppSettings

class VideoTuningTest {
    @Test fun directInputsReuseStorageAndRespectShape() {
        val input = DirectFloatInput()
        val first = input.fill(floatArrayOf(1f, 2f, 3f))
        assertTrue(first.isDirect)
        assertEquals(java.nio.ByteOrder.nativeOrder(), first.order())
        first.get()
        val small = input.fill(floatArrayOf(5f))
        assertSame(first, small)
        assertEquals(1, small.remaining())
        assertEquals(5f, small.get(), 0f)
        assertEquals(4, input.fill(FloatArray(4)).remaining())
    }

    @Test fun fullQualityForEveryVideoPreset() {
        for (preset in QualityPreset.entries) {
            val prefs = AppSettings(qualityPreset = preset, colorMatch = false, detSize = 320,
                useEnhancer = preset.useEnhancer, maskFeather = 0f)
            val video = prefs.forMedia(true)
            assertEquals(640, video.detSize)
            assertEquals(prefs.useEnhancer, video.useEnhancer)
            assertTrue(video.colorMatch && video.maskFeather > 0f)
            assertEquals(prefs, prefs.forMedia(false))
        }
    }

    @Test fun rectangularInputIsStrideAligned() {
        assertEquals(DetectorSize(320, 180, 320, 192), detectorSize(1920, 1080, 320, true))
        assertEquals(DetectorSize(180, 320, 192, 320), detectorSize(1080, 1920, 320, true))
        assertEquals(DetectorSize(480, 270, 480, 480), detectorSize(1920, 1080, 480, false))
        for (i in 1..512) {
            val d = detectorSize(i, 256, 320, true)
            assertTrue(d.width <= d.inputW && d.height <= d.inputH)
            assertEquals(0, d.inputW % 32 + d.inputH % 32)
        }
    }
}
