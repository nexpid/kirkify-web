package xyz.nexpid.kirkify.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/** The verified 128px model has fixed FP32 I/O. Pinned outputs are owned by this
 * class, never by OrtSession.Result. Only accessed under OnnxFaceEngine's mutex. */
internal class SwapBuffers(env: OrtEnvironment) : AutoCloseable {
    private val owned = mutableListOf<OnnxTensor>()
    private fun direct(size: Int) = ByteBuffer.allocateDirect(4 * size)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()

    private val image = direct(3 * 128 * 128)
    private val source = direct(512)
    private val output = direct(3 * 128 * 128)
    private val inputs: Map<String, OnnxTensor>
    private val outputs: Map<String, OnnxTensor>
    private var lastSource: FloatArray? = null

    init {
        fun tensor(buffer: FloatBuffer, vararg shape: Long) =
            OnnxTensor.createTensor(env, buffer, shape).also { owned.add(it) }
        try {
            inputs = mapOf("target" to tensor(image, 1, 3, 128, 128), "source" to tensor(source, 1, 512))
            outputs = mapOf("output" to tensor(output, 1, 3, 128, 128))
        } catch (failure: Throwable) {
            close()
            throw failure
        }
    }

    fun prepare(blob: FloatArray, identity: FloatArray) {
        image.rewind()
        image.put(blob)
        image.rewind()
        // Projected embeddings are immutable for the lifetime of a video.
        if (identity !== lastSource) {
            source.rewind()
            source.put(identity)
            source.rewind()
            lastSource = identity
        }
    }

    fun infer(session: OrtSession) {
        session.run(inputs, outputs).close()
    }

    fun read(dest: FloatArray) {
        output.rewind()
        output.get(dest)
        output.rewind()
    }

    override fun close() {
        owned.forEach { it.close() }
        owned.clear()
    }
}
