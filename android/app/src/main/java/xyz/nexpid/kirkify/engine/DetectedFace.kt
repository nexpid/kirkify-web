package xyz.nexpid.kirkify.engine

import android.graphics.Bitmap

/** Represents a detected face in an image or video frame. */
data class DetectedFace(
    val index: Int,
    /** Pixel coordinates [x1, y1, x2, y2]. */
    val bbox: FloatArray,
    /** Normalized coordinates [x1, y1, x2, y2] in [0..1]. */
    val bboxNorm: FloatArray,
    /** Five facial landmarks [leftEye, rightEye, nose, leftMouth, rightMouth]. */
    val kps: Array<FloatArray>,
    val score: Float,
    val embedding: FloatArray? = null,
    val thumbnail: Bitmap? = null,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is DetectedFace) return false
        return index == other.index && score == other.score && bbox.contentEquals(other.bbox)
    }

    override fun hashCode(): Int = 31 * index + score.hashCode()
}

enum class AiBackend(val label: String, val description: String) {
    AUTO("Auto", "Video použije nejrychlejší ověřený výsledek na tomto zařízení."),
    GPU_FP16("WebGPU FP16", "Pouze ověřený INSwapper pro video."),
    GPU("GPU (Vulkan)", "WebGPU přes Vulkan. Výkon závisí na ovladači GPU."),
    NNAPI("NNAPI (NPU/GPU FP16)", "Jen diagnostika, mimo export videa."),
    XNNPACK("XNNPACK (CPU)", "Optimalizované výpočty na CPU. Vyzkoušej při potížích s GPU."),
    QNN("QNN (Snapdragon)", "Pro fotky, video využívá ověřený backend."),
    CPU("CPU (Základní)", "Bez akcelerace (fallback)"),
}

enum class QualityPreset(
    val label: String,
    val subtitle: String,
    val useEnhancer: Boolean,
    val enhancerBlend: Float,
    val maskFeather: Float,
    val colorMatch: Boolean,
    val detSize: Int,
    val videoBitrateMbps: Int,
) {
    FAST("Rychlá", "Bez GFPGAN", false, 0f, 0.14f, true, 320, 6),
    HD("HD", "GFPGAN 80%", true, 0.80f, 0.15f, true, 640, 10),
    ULTRA("Ultra HD", "100% + Ostření", true, 1.0f, 0.15f, true, 640, 16),
}

data class SwapOptions(
    val useEnhancer: Boolean = true,
    val enhancerBlend: Float = 0.80f,
    val maskFeather: Float = 0.15f,
    val colorMatch: Boolean = true,
    val detSize: Int = 640,
    val detThresh: Float = 0.50f,
    val videoBitrateMbps: Int = 10,
    val swapAllFaces: Boolean = true,
    val selectedFaceIndices: Set<Int> = emptySet(),
    val targetEmbeddings: List<FloatArray> = emptyList(),
    val similarityThresh: Float = 0.36f,
)
