package xyz.nexpid.kirkify.engine

import org.junit.Assert.*
import org.junit.Test

class BackendBenchmarkTest {
    @Test fun recommendsOnlyFinishedValidResults() {
        val state = BenchmarkState(results = listOf(
            BackendResult(AiBackend.CPU, 100),
            BackendResult(AiBackend.GPU, reason = "unavailable"),
            BackendResult(AiBackend.NNAPI, 0),
            BackendResult(AiBackend.XNNPACK, 80),
        ))
        assertEquals(AiBackend.XNNPACK, state.fastest?.backend)
        assertNull(state.copy(running = AiBackend.GPU).fastest)
        assertNull(state.copy(message = "cancelled").fastest)
        assertNull(BenchmarkState().fastest)
    }

    @Test fun ssimAndPsnrRejectBlackOrCorruptCrops() {
        val pixels = IntArray(128 * 128) { (it % 250 + 2) * 0x010101 }
        val identity = cropQuality(pixels, pixels)
        assertEquals(1.0, identity.ssim, 1e-10)
        assertTrue(identity.psnr.isInfinite())
        val rounded = cropQuality(pixels, pixels.map { it + 0x010101 }.toIntArray())
        assertTrue(rounded.ssim > .96)
        assertEquals(48.1308, rounded.psnr, .001)
        assertTrue(cropQuality(pixels, IntArray(pixels.size)).ssim < .96)
    }

    @Test fun threadLimitAndFallback() {
        assertEquals(1, CpuPlan.workerCount(1, emptyList()))
        assertEquals(2, CpuPlan.workerCount(8, emptyList()))
        assertEquals(4, CpuPlan.workerCount(8, List(8) { 1024L }))
        assertEquals(3, CpuPlan.workerCount(8, listOf(400,400,400,400,400,900,900,1024)))
        assertEquals(listOf(0, 2, 4, 6, 8), CpuPlan.threadOptions(8))
        assertEquals(listOf(0, 2, 4), CpuPlan.threadOptions(4))
    }

    @Test fun fp16RoundingMatchesTheOfflineConverter() {
        assertEquals(0x3c00, Fp16Weights.half(1f.toRawBits()))
        assertEquals(0xbc00, Fp16Weights.half((-1f).toRawBits()))
        assertEquals(0x3c00, Fp16Weights.half(0x3f801000))
        assertEquals(0x3c02, Fp16Weights.half(0x3f803000))
        assertEquals(1, Fp16Weights.half(1))
        assertEquals(0, Fp16Weights.half(0))
    }

    @Test fun diagnosticNnapiNeverWins() {
        val state = BenchmarkState(results = listOf(BackendResult(AiBackend.NNAPI, 1), BackendResult(AiBackend.CPU, 5)))
        assertEquals(AiBackend.CPU, state.fastest?.backend)
    }

    @Test fun rejectedTimedBackendNeverWins() {
        val state = BenchmarkState(results = listOf(
            BackendResult(AiBackend.GPU_FP16, 10, reason = "SSIM pod 0,96"),
            BackendResult(AiBackend.CPU, 100),
        ))
        assertEquals(AiBackend.CPU, state.fastest?.backend)
        assertFalse(state.results.first().passed)
    }
}
