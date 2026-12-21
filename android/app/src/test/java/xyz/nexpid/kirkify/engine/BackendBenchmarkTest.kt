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

    @Test fun toleratesRoundingButRejectsCorruptResults() {
        val pixels = IntArray(128 * 128)
        BackendBenchmark.fillTestPattern(pixels)
        assertEquals(0xff000000.toInt(), pixels.first())
        assertEquals(0xfffefefe.toInt(), pixels.last())
        assertTrue(BackendBenchmark.agrees(pixels, pixels.map { it + 0x010101 }.toIntArray()))
        assertFalse(BackendBenchmark.agrees(pixels, IntArray(pixels.size)))
        assertFalse(BackendBenchmark.agrees(pixels, IntArray(1)))
        assertFalse(BackendBenchmark.agrees(IntArray(0), IntArray(0)))
    }
}
