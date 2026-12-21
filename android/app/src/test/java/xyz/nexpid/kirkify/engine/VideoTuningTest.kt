package xyz.nexpid.kirkify.engine

import org.junit.Assert.*
import org.junit.Test
import xyz.nexpid.kirkify.data.AppSettings

class VideoTuningTest {
    private val cache = VideoSwapCache()
    private val face = floatArrayOf(20f, 20f, 120f, 120f)
    private val pixels = IntArray(128 * 128) { 0xff606060.toInt() }
    private val result = IntArray(pixels.size) { 42 }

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

    @Test fun mediaTekDetection() {
        assertTrue(isMediaTek("MediaTek", "unknown", "unknown"))
        assertTrue(isMediaTek("", "Dimensity 9500s", ""))
        assertTrue(isMediaTek("", "MT6991", ""))
        assertTrue(isMediaTek("", "", "mt6895"))
        assertFalse(isMediaTek("Qualcomm", "SM8650", "qcom"))
        assertFalse(isMediaTek("", "", ""))
    }

    @Test fun turboLeavesPhotosAndTimingAlone() {
        val prefs = AppSettings(turboVideo = true)
        val video = prefs.forMedia(true)
        assertFalse(video.useEnhancer)
        assertEquals(320, video.detSize)
        assertEquals(1, video.frameStep)
        assertEquals(prefs.videoBitrateMbps, video.videoBitrateMbps)
        assertEquals(AppSettings(), prefs.forMedia(false))
        assertEquals(3, prefs.copy(frameStep = 3).forMedia(true).frameStep)
        assertEquals(AppSettings(), AppSettings().forMedia(true))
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

    @Test fun reuseIsBoundedAndIndependentOfScratchBuffers() {
        val source = pixels.copyOf()
        cache.save(0, face, source, result)
        result.fill(0)
        source.fill(0)
        assertEquals(42, cache.lookup(33_333, face, pixels)!!.first())
        assertNotNull(cache.lookup(66_666, face, pixels))
        assertNull(cache.lookup(80_000, face, pixels))
        cache.save(90_000, face, pixels, result)
        cache.clear()
        assertNull(cache.lookup(120_000, face, pixels))
    }

    @Test fun rejectsMotionCutsAndGaps() {
        cache.save(10_000, face, pixels, result)
        assertNull(cache.lookup(9_000, face, pixels))
        assertNull(cache.lookup(101_000, face, pixels))
        assertNull(cache.lookup(40_000, floatArrayOf(40f, 20f, 140f, 120f), pixels))
        val mouth = pixels.copyOf()
        for (y in 80 until 96) mouth.fill(0, 128 * y + 48, 128 * y + 64)
        assertNull(cache.lookup(40_000, face, mouth))
        assertNull(cache.lookup(40_000, face, IntArray(pixels.size) { 0xff505050.toInt() }))
        assertNotNull(cache.lookup(40_000, face, IntArray(pixels.size) { 0xff646464.toInt() }))
    }

    @Test fun staticSequenceRunsOneInferencePerThreeFrames() {
        var calls = 0
        repeat(30) {
            val pts = it * 33_333L
            if (cache.lookup(pts, face, pixels) == null) {
                cache.save(pts, face, pixels, result)
                calls++
            }
        }
        assertEquals(10, calls)
        assertNull(VideoInference(false).cache)
        assertNull(VideoInference(true).cache!!.lookup(999_990, face, pixels))
    }
}
