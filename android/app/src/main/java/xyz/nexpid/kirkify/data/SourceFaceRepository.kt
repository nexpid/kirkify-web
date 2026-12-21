package xyz.nexpid.kirkify.data

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import xyz.nexpid.kirkify.engine.AiBackend
import xyz.nexpid.kirkify.engine.DetectedFace
import xyz.nexpid.kirkify.engine.FaceMath
import xyz.nexpid.kirkify.engine.OnnxFaceEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID
import kotlin.random.Random

enum class SourceMode(val label: String) {
    HD_KIRK("HD Kirk"),
    RANDOM_KIRK("Náhodný"),
    SELECTED("Vybrané"),
}

data class SourceFaceItem(
    val id: String,
    val name: String,
    val isBuiltin: Boolean,
    val isHd: Boolean,
    val assetPath: String? = null,
    val filePath: String? = null,
)

data class SelectedSourceRef(
    val sourceId: String,
    val faceIndex: Int = 0,
)

class SourceFaceRepository(
    private val context: Context,
    private val engine: OnnxFaceEngine,
) {
    private val facesDir = File(context.filesDir, "faces").apply { mkdirs() }
    private val metaFile = File(facesDir, "library.json")
    private val embCacheFile = File(facesDir, "embeddings_cache_v1.json")
    private val hdKirkIds = setOf("kirk_0", "kirk_3", "kirk_5", "kirk_7")
    private val embeddingCache = mutableMapOf<String, List<DetectedFace>>()
    private val sourceLock = Mutex()
    private var dirty = false
    private var diskEmbeddingsLoaded = false

    private fun loadDiskEmbeddingsIfNeeded() {
        if (diskEmbeddingsLoaded) return
        diskEmbeddingsLoaded = true
        if (!embCacheFile.exists()) return
        runCatching {
            val root = JSONObject(embCacheFile.readText())
            val keys = root.keys()
            while (keys.hasNext()) {
                val id = keys.next()
                val arr = root.getJSONArray(id)
                val faces = buildList {
                    for (i in 0 until arr.length()) {
                        val embArr = arr.getJSONArray(i)
                        val emb = FloatArray(embArr.length()) { k -> embArr.getDouble(k).toFloat() }
                        add(
                            DetectedFace(
                                index = i,
                                bbox = floatArrayOf(0f, 0f, 0f, 0f),
                                bboxNorm = floatArrayOf(0f, 0f, 0f, 0f),
                                kps = Array(5) { floatArrayOf(0f, 0f) },
                                score = 1f,
                                embedding = emb,
                                thumbnail = null,
                            )
                        )
                    }
                }
                if (faces.isNotEmpty()) {
                    embeddingCache[id] = faces
                }
            }
        }
    }

    private fun persistDiskEmbeddings() {
        runCatching {
            val root = JSONObject()
            for ((id, faces) in embeddingCache) {
                val arr = JSONArray()
                for (f in faces) {
                    val emb = f.embedding ?: continue
                    val embArr = JSONArray()
                    for (v in emb) embArr.put(v.toDouble())
                    arr.put(embArr)
                }
                if (arr.length() > 0) root.put(id, arr)
            }
            embCacheFile.writeText(root.toString())
            dirty = false
        }
    }

    suspend fun clearEmbeddingCache() = withContext(Dispatchers.IO) {
        sourceLock.withLock {
            embeddingCache.clear()
            dirty = false
            runCatching { embCacheFile.delete() }
        }
    }

    private val builtins by lazy {
        (context.assets.list("kirks") ?: emptyArray())
            .filter { it.endsWith(".jpg", true) || it.endsWith(".png", true) }
            .sorted()
            .map { fileName ->
                val id = fileName.substringBeforeLast(".")
                SourceFaceItem(
                    id = id,
                    name = id.replace("_", " ").replaceFirstChar { it.uppercase() },
                    isBuiltin = true,
                    isHd = id in hdKirkIds,
                    assetPath = "kirks/$fileName",
                )
            }
    }

    suspend fun listAll(): Pair<List<SourceFaceItem>, List<SourceFaceItem>> =
        sourceLock.withLock { loadCustomItems() to builtins }

    private fun loadCustomItems(): List<SourceFaceItem> {
        if (!metaFile.exists()) return emptyList()
        return runCatching {
            val arr = JSONArray(metaFile.readText())
            buildList {
                for (i in 0 until arr.length()) {
                    val obj = arr.getJSONObject(i)
                    val path = obj.getString("filePath")
                    if (File(path).exists()) {
                        add(
                            SourceFaceItem(
                                id = obj.getString("id"),
                                name = obj.getString("name"),
                                isBuiltin = false,
                                isHd = true,
                                filePath = path,
                            )
                        )
                    }
                }
            }
        }.getOrDefault(emptyList())
    }

    private fun saveCustomItems(items: List<SourceFaceItem>) {
        val arr = JSONArray()
        items.forEach {
            arr.put(
                JSONObject().apply {
                    put("id", it.id)
                    put("name", it.name)
                    put("filePath", it.filePath)
                }
            )
        }
        metaFile.writeText(arr.toString())
    }

    private val importDispatcher = Dispatchers.IO.limitedParallelism(2)

    suspend fun addCustomFromUri(uri: Uri, name: String? = null): SourceFaceItem = withContext(importDispatcher) {
        val id = "custom_${UUID.randomUUID().toString().take(8)}"
        val bmp = MediaRepository.decodeBitmapFromUri(context, uri, maxDim = 1280)
            ?: error("Nepodařilo se načíst vybraný obrázek.")
        val dest = File(facesDir, "$id.jpg")
        dest.outputStream().use { out ->
            bmp.compress(Bitmap.CompressFormat.JPEG, 92, out)
        }
        sourceLock.withLock {
            val customs = loadCustomItems()
            val item = SourceFaceItem(
                id = id,
                name = name?.takeIf { it.isNotBlank() } ?: "Vlastní ${customs.size + 1}",
                isBuiltin = false,
                isHd = true,
                filePath = dest.absolutePath,
            )
            saveCustomItems(listOf(item) + customs)
            item
        }
    }

    suspend fun deleteCustom(id: String) = withContext(Dispatchers.IO) {
        sourceLock.withLock {
            val items = loadCustomItems()
            val target = items.firstOrNull { it.id == id } ?: return@withLock
            target.filePath?.let { File(it).delete() }
            ThumbnailCache.remove(id)
            loadDiskEmbeddingsIfNeeded()
            embeddingCache.remove(id)
            persistDiskEmbeddings()
            saveCustomItems(items.filterNot { it.id == id })
        }
    }

    suspend fun loadBitmap(item: SourceFaceItem, maxDim: Int = 1024): Bitmap = withContext(Dispatchers.IO) {
        decodeSource(context, item, maxDim) ?: error("Nelze načíst zdrojový obrázek ${item.name}.")
    }

    suspend fun detectFacesInSource(
        item: SourceFaceItem,
        backend: AiBackend,
    ): Pair<Bitmap, List<DetectedFace>> = withContext(Dispatchers.IO) {
        sourceLock.withLock {
            val bmp = loadBitmap(item)
            loadDiskEmbeddingsIfNeeded()
            val faces = engine.detectFaces(
                bmp,
                detSize = 640,
                detThresh = 0.45f,
                backend = backend,
                includeThumbnails = false,
            )
            embeddingCache[item.id] = faces
            persistDiskEmbeddings()
            bmp to faces
        }
    }

    suspend fun resolveSourceEmbedding(
        mode: SourceMode,
        selections: List<SelectedSourceRef>,
        backend: AiBackend = AiBackend.AUTO,
    ): Pair<FloatArray, String> = withContext(Dispatchers.IO) {
        sourceLock.withLock {
            loadDiskEmbeddingsIfNeeded()
            val effective = if (mode == SourceMode.SELECTED && selections.isEmpty()) SourceMode.HD_KIRK else mode
            val result = resolveLocked(effective, selections, backend)
            if (dirty) persistDiskEmbeddings()
            result
        }
    }

    private suspend fun resolveLocked(
        mode: SourceMode,
        selections: List<SelectedSourceRef>,
        backend: AiBackend,
    ): Pair<FloatArray, String> {
        return when (mode) {
            SourceMode.RANDOM_KIRK -> {
                val shuffled = builtins.shuffled(Random(System.currentTimeMillis()))
                for (item in shuffled) {
                    val faces = getOrDetectFaces(item, backend)
                    val emb = faces.firstOrNull()?.embedding
                    if (emb != null) return emb to "Náhodný (${item.name})"
                }
                error("V žádném výchozím Kirk obrázku nebyl nalezen obličej.")
            }
            SourceMode.HD_KIRK -> {
                val hd = builtins.filter { it.isHd }.ifEmpty { builtins }
                val collected = hd.mapNotNull { item ->
                    getOrDetectFaces(item, backend).firstOrNull()?.embedding
                }
                if (collected.isEmpty()) error("V žádném HD Kirk obrázku nebyl nalezen obličej.")
                FaceMath.averageEmbeddings(collected) to "HD Kirk (${collected.size} fotek)"
            }
            SourceMode.SELECTED -> {
                val allById = (loadCustomItems() + builtins).associateBy { it.id }
                val collected = mutableListOf<FloatArray>()
                val labels = mutableListOf<String>()
                for (ref in selections) {
                    val item = allById[ref.sourceId] ?: continue
                    val faces = getOrDetectFaces(item, backend)
                    if (faces.isEmpty()) continue
                    val f = faces[ref.faceIndex.coerceIn(0, faces.lastIndex)]
                    f.embedding?.let {
                        collected.add(it)
                        labels.add("${item.name}#${f.index}")
                    }
                }
                if (collected.isEmpty()) error("Ve vybraných fotkách nebyl detekován žádný obličej.")
                val label = if (collected.size == 1) labels.first() else "Průměr (${collected.size})"
                FaceMath.averageEmbeddings(collected) to label
            }
        }
    }

    private suspend fun getOrDetectFaces(item: SourceFaceItem, backend: AiBackend): List<DetectedFace> {
        embeddingCache[item.id]?.let { return it }
        val bmp = loadBitmap(item, maxDim = 960)
        val faces = engine.detectFaces(
            bmp,
            detSize = 640,
            detThresh = 0.45f,
            backend = backend,
            includeThumbnails = false,
        )
        embeddingCache[item.id] = faces
        dirty = true
        return faces
    }
}
