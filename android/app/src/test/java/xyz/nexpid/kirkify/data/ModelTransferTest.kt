package xyz.nexpid.kirkify.data

import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Test
import java.io.ByteArrayOutputStream

class ModelTransferTest {
    private val digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

    @Test fun validatesAndReportsBytes() = runBlocking {
        val out = ByteArrayOutputStream()
        var bytes = 0L
        copyModel("abc".byteInputStream(), out, 3, digest) { bytes = it }
        assertEquals(3L, bytes)
        assertEquals("abc", out.toString("UTF-8"))
    }

    @Test fun rejectsTruncationOverflowAndCorruption() {
        for (data in listOf("ab", "abcd", "abd")) {
            assertThrows(IllegalStateException::class.java) {
                runBlocking { copyModel(data.byteInputStream(), ByteArrayOutputStream(), 3, digest) {} }
            }
        }
    }

    @Test fun cancelledTransferStopsBeforeNextChunk() = runBlocking {
        val out = ByteArrayOutputStream()
        val data = ByteArray(300000)
        val task = launch {
            copyModel(data.inputStream(), out, data.size.toLong(), digest) { cancel() }
        }
        task.join()
        assertTrue(task.isCancelled)
        assertTrue(out.size() in 1 until data.size)
    }
}
