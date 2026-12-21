package xyz.nexpid.kirkify.engine

/** Measure only the swapper. A missing time is never eligible for recommendation. */
data class BackendResult(val backend: AiBackend, val nanos: Long? = null, val reason: String? = null, val nodes: String? = null)

data class BenchmarkState(
    val running: AiBackend? = null,
    val results: List<BackendResult> = emptyList(),
    val message: String? = null,
) {
    val fastest: BackendResult?
        get() = if (running != null || message != null) null else
            results.filter { it.backend != AiBackend.NNAPI && (it.nanos ?: 0) > 0 }.minByOrNull { it.nanos!! }
}

internal object BackendBenchmark {
    val candidates = listOf(AiBackend.CPU, AiBackend.XNNPACK, AiBackend.GPU_FP16, AiBackend.GPU, AiBackend.NNAPI)
}
