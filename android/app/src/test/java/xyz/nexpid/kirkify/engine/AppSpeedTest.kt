package xyz.nexpid.kirkify.engine

import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Test
import xyz.nexpid.kirkify.data.sampleSize
import xyz.nexpid.kirkify.video.framePoolSize
import xyz.nexpid.kirkify.ui.PhotoRenderCache

class AppSpeedTest {
    @Test fun boundedFramePool() {
        val mib = 1024L * 1024
        assertEquals(4, framePoolSize(1920, 1080, 256 * mib))
        assertEquals(3, framePoolSize(1920, 1080, 96 * mib))
        assertEquals(2, framePoolSize(1080, 1920, 64 * mib))
        assertEquals(2, framePoolSize(3840, 2160, 512 * mib))
    }

    @Test fun thumbnailsDecodeCloseToDisplayResolution() {
        assertEquals(1, sampleSize(300, 240, 360))
        assertEquals(1, sampleSize(719, 500, 360))
        assertEquals(2, sampleSize(720, 500, 360))
        assertEquals(8, sampleSize(4032, 3024, 360))
        assertEquals(8, sampleSize(3024, 4032, 360))
    }

    @Test fun previewAndExportReuseOnlyAnUnchangedImage() = runBlocking {
        val cache = PhotoRenderCache<Any>()
        val bitmap = Any()
        val src = floatArrayOf(1f, 0f)
        val opts = SwapOptions(swapAllFaces = false, selectedFaceIndices = setOf(0))
        var calls = 0
        suspend fun render(
            image: Any = bitmap,
            generation: Int = 0,
            settings: SwapOptions = opts,
            backend: AiBackend = AiBackend.AUTO,
            enhancer: Boolean = true,
            source: FloatArray = src,
        ) = cache.render(image, generation, settings, backend, enhancer, source) {
            Any() to ++calls
        }
        val preview = render()
        assertSame(preview.first, render(source = src.copyOf()).first)
        assertEquals(1, calls)
        src[0] = 0.9f
        assertEquals(2, render().second)
        assertEquals(3, render(image = Any()).second)
        assertEquals(4, render().second)
        assertEquals(5, render(generation = 1).second)
        render()
        assertEquals(7, render(backend = AiBackend.CPU).second)
        render()
        assertEquals(9, render(enhancer = false).second)
        render()
        assertEquals(11, render(settings = opts.copy(selectedFaceIndices = setOf(1))).second)
        assertEquals(12, render(settings = opts.copy(maskFeather = 0.1f)).second)
        render()
        cache.clear()
        assertEquals(14, render().second)
    }

    @Test fun halfLookupMatchesAllBitPatternsIncludingInvalidValues() {
        val n = 65536
        val rgb = ShortArray(n * 3) { it.toShort() }
        val output = IntArray(n)
        assertEquals(2048, EnhancerChannels.unpack(rgb, output))
        for (i in 0 until n) {
            val value = FaceMath.halfToFloat(i.toShort())
            val c = FaceMath.toByteChannel((value.coerceIn(-1f, 1f) + 1f) * 127.5f)
            assertEquals(0xff000000.toInt() or (c * 0x010101), output[i])
        }
        for (i in 0..255) {
            assertEquals(FaceMath.floatToHalf(i * (1f / 127.5f) - 1f), EnhancerChannels.input[i])
        }
    }

    @Test fun planarRgbAndInvalidPixelCount() {
        val rgb = shortArrayOf(0x3c00, 0x7c00, 0, 0x7e00, 0xbc00.toShort(), 0)
        val output = IntArray(2)
        assertEquals(1, EnhancerChannels.unpack(rgb, output))
        assertEquals(0xffff8000.toInt(), output[0])
        assertEquals(0xffff0080.toInt(), output[1])
    }

    @Test fun hdBlendAndSharpenUseSeparateBuffers() {
        val base = IntArray(9) { 0xff000000.toInt() }
        val result = IntArray(9) { 0xff808080.toInt() }
        result[4] = 0xffc0c0c0.toInt()
        FaceMath.blendPixels(result, base, 0.5f)
        assertEquals(0xff606060.toInt(), result[4])
        FaceMath.sharpenCrop(result, base, 3, 3, 0.25f)
        assertEquals(0xff686868.toInt(), base[4])
        assertEquals(0xff404040.toInt(), base[0])
        assertEquals(0xff3e3e3e.toInt(), base[1])
    }
}
