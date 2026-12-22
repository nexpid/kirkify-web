package xyz.nexpid.kirkify.engine

import java.io.File

/** Bound ORT/XNNPACK worker counts. Android controls thread placement and thermal limits. */
internal object CpuPlan {
    fun workerCount(allowed: Int, capacities: List<Long>): Int {
        val maximum = allowed.coerceIn(1, 4)
        if (capacities.size != allowed || capacities.any { it <= 0L }) return minOf(maximum, 2)
        val sorted = capacities.sorted()
        val split = (1 until sorted.size).maxByOrNull { sorted[it].toDouble() / sorted[it-1] }
        if (split == null || sorted[split] < sorted[split-1] * 1.12) return maximum
        return (sorted.size - split).coerceIn(1, maximum)
    }

    val availableCores: Int
        get() = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)

    val threads: Int by lazy {
        val cores = availableCores
        val paths = (0 until cores).map { File("/sys/devices/system/cpu/cpu$it") }
        fun read(path: String) = paths.mapNotNull {
            runCatching { File(it, path).readText().trim().toLong() }.getOrNull()
        }
        val capacities = read("cpu_capacity")
        workerCount(cores, if (capacities.size == cores) capacities else read("cpufreq/cpuinfo_max_freq"))
    }

    fun resolveThreads(override: Int): Int =
        if (override > 0) override.coerceIn(1, availableCores) else threads

    fun threadOptions(cores: Int = availableCores): List<Int> =
        buildList {
            add(0) // Auto
            for (n in listOf(2, 4, 6, 8)) {
                if (n <= cores) add(n)
            }
            if (cores > 8) add(cores)
        }
}
