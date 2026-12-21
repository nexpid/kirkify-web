package xyz.nexpid.kirkify.engine

import org.junit.Assert.*
import org.junit.Test
import java.io.StringWriter

class FrameProfileTest {
    @Test fun nearestRankAndMeansIncludeFramesWithoutFaces() {
        val profile = FrameProfile()
        assertEquals(0.0, profile.p95Ms(Stage.SWAP), 0.0)
        repeat(300) { i ->
            val sample = FrameSample()
            sample.add(Stage.SWAP, i * 1_000_000L)
            sample.add(Stage.BLEND, 2_000_000L)
            sample.add(Stage.BLEND, 500_000L)
            profile.record(i * 33_333L, if (i == 0) 0 else 1, sample, "CPU", "")
        }
        assertEquals(149.5, profile.meanMs(Stage.SWAP), 0.0)
        assertEquals(284.0, profile.p95Ms(Stage.SWAP), 0.0)
        assertEquals(2.5, profile.meanMs(Stage.BLEND), 0.0)
        assertEquals(0.0, profile.p95Ms(Stage.ENHANCE), 0.0)
    }

    @Test fun csvRetainsPtsAndFractionalMillis() {
        val stream = StringWriter()
        stream.buffered().use { w ->
            val profile = FrameProfile(w)
            val sample = FrameSample()
            sample.add(Stage.DECODE, 125_000L)
            profile.record(10001, 2, sample, "CPU, 2t", "CPU 249")
        }
        val lines = stream.toString().trim().lines()
        assertEquals(2, lines.size)
        assertTrue(lines[1].startsWith("10001,2,0.125,"))
        assertEquals(lines[0].split(',').size, lines[1].split(',').size)
    }
}
