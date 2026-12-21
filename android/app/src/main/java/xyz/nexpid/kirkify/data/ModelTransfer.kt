package xyz.nexpid.kirkify.data

import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import java.io.InputStream
import java.io.OutputStream
import java.security.MessageDigest

/** Validate while streaming, without loading a second copy of the model into memory. */
internal suspend fun copyModel(
    input: InputStream,
    output: OutputStream,
    expectedSize: Long,
    expectedSha256: String,
    progress: (Long) -> Unit,
) {
    val digest = MessageDigest.getInstance("SHA-256")
    val buffer = ByteArray(128 * 1024)
    var count = 0L
    val context = currentCoroutineContext()
    while (true) {
        context.ensureActive()
        val n = input.read(buffer)
        if (n < 0) break
        count += n
        check(count <= expectedSize) { "Velikost modelu neodpovídá této verzi aplikace." }
        digest.update(buffer, 0, n)
        output.write(buffer, 0, n)
        progress(count)
    }
    context.ensureActive()
    check(count == expectedSize) { "Neúplný model. Zkus stažení znovu." }
    val actual = digest.digest().joinToString("") { "%02x".format(it) }
    check(actual == expectedSha256) { "Kontrolní součet modelu nesouhlasí. Zkus stažení znovu." }
}
