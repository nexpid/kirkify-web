package xyz.nexpid.kirkify.ui

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import xyz.nexpid.kirkify.KirkifyApp
import xyz.nexpid.kirkify.data.AppSettings
import xyz.nexpid.kirkify.data.MediaRepository
import xyz.nexpid.kirkify.data.ModelSpec
import xyz.nexpid.kirkify.data.ModelUiState
import xyz.nexpid.kirkify.data.SelectedSourceRef
import xyz.nexpid.kirkify.data.SourceFaceItem
import xyz.nexpid.kirkify.data.SourceMode
import xyz.nexpid.kirkify.data.VideoInfo
import xyz.nexpid.kirkify.engine.AiBackend
import xyz.nexpid.kirkify.engine.DetectedFace
import xyz.nexpid.kirkify.engine.QualityPreset
import xyz.nexpid.kirkify.engine.SwapOptions
import xyz.nexpid.kirkify.service.VideoJobBus
import xyz.nexpid.kirkify.service.VideoJobState
import xyz.nexpid.kirkify.service.VideoJobStatus
import xyz.nexpid.kirkify.service.VideoProcessingService
import xyz.nexpid.kirkify.ui.theme.ThemeMode
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

data class StudioUiState(
    val mediaUri: Uri? = null,
    val mediaName: String = "",
    val isVideo: Boolean = false,
    val videoInfo: VideoInfo? = null,
    val videoScrubMs: Long = 0L,
    val baseBitmap: Bitmap? = null,
    val previewBitmap: Bitmap? = null,
    val showingPreview: Boolean = false,
    val previewMeta: String = "",
    val detectedFaces: List<DetectedFace> = emptyList(),
    val swapAllFaces: Boolean = true,
    val selectedTargetFaces: Set<Int> = emptySet(),
    val isDetecting: Boolean = false,
    val isGeneratingPreview: Boolean = false,
    val isRenderingImage: Boolean = false,
    val outputImageBitmap: Bitmap? = null,
    val outputImageFile: File? = null,
    val sourceMode: SourceMode = SourceMode.HD_KIRK,
    val selectedSources: List<SelectedSourceRef> = emptyList(),
    val message: String? = null,
    val error: String? = null,
)

data class SourceInspectorState(
    val item: SourceFaceItem,
    val bitmap: Bitmap? = null,
    val faces: List<DetectedFace> = emptyList(),
    val isLoading: Boolean = true,
    val error: String? = null,
)

class MainViewModel(application: Application) : AndroidViewModel(application) {
    private val app = application as KirkifyApp
    val modelManager = app.modelManager

    val settings: StateFlow<AppSettings> = app.settingsStore.settings.stateIn(
        viewModelScope,
        SharingStarted.Eagerly,
        app.settingsStore.initialSettings,
    )
    val modelStates: StateFlow<List<ModelUiState>> = app.modelManager.states
    val videoJobState: StateFlow<VideoJobState> = VideoJobBus.state

    private val _studio = MutableStateFlow(StudioUiState())
    val studio: StateFlow<StudioUiState> = _studio.asStateFlow()

    private val _customSources = MutableStateFlow<List<SourceFaceItem>>(emptyList())
    val customSources: StateFlow<List<SourceFaceItem>> = _customSources.asStateFlow()

    private val _builtinSources = MutableStateFlow<List<SourceFaceItem>>(emptyList())
    val builtinSources: StateFlow<List<SourceFaceItem>> = _builtinSources.asStateFlow()

    private val _inspector = MutableStateFlow<SourceInspectorState?>(null)
    val inspector: StateFlow<SourceInspectorState?> = _inspector.asStateFlow()

    val activeBackend: StateFlow<String> = app.faceEngine.activeBackendState

    init {
        refreshSources()
    }

    fun refreshSources() {
        viewModelScope.launch {
            val (customs, builtins) = withContext(Dispatchers.IO) {
                app.sourceFaceRepo.listAll()
            }
            _customSources.value = customs
            _builtinSources.value = builtins
        }
    }

    fun clearBannerMessages() {
        _studio.update { it.copy(message = null, error = null) }
    }

    // ==================== Settings & Theme ====================

    fun setThemeMode(mode: ThemeMode) {
        viewModelScope.launch { app.settingsStore.update { it.copy(themeMode = mode) } }
    }

    fun setDynamicColor(enabled: Boolean) {
        viewModelScope.launch { app.settingsStore.update { it.copy(dynamicColor = enabled) } }
    }

    fun setAiBackend(backend: AiBackend) {
        viewModelScope.launch {
            app.settingsStore.update { it.copy(aiBackend = backend) }
            if (VideoJobBus.state.value.status != VideoJobStatus.RUNNING) {
                app.faceEngine.unload()
            }
        }
    }

    fun applyQualityPreset(preset: QualityPreset) {
        val isVideo = studio.value.isVideo
        viewModelScope.launch {
            app.settingsStore.update {
                it.copy(
                    qualityPreset = preset,
                    turboVideo = !isVideo && it.turboVideo,
                    useEnhancer = preset.useEnhancer,
                    enhancerBlend = preset.enhancerBlend,
                    maskFeather = preset.maskFeather,
                    colorMatch = preset.colorMatch,
                    detSize = preset.detSize,
                    videoBitrateMbps = preset.videoBitrateMbps,
                )
            }
        }
    }

    fun updateAdvanced(transform: (AppSettings) -> AppSettings) {
        viewModelScope.launch { app.settingsStore.update(transform) }
    }

    // ==================== Models ====================

    fun downloadModel(spec: ModelSpec) = app.modelManager.startDownload(spec)
    fun downloadRecommendedModels() = app.modelManager.downloadRecommended()
    fun cancelModelDownload(spec: ModelSpec) = app.modelManager.cancelDownload(spec)
    fun deleteModel(spec: ModelSpec) = viewModelScope.launch {
        app.faceEngine.unload()
        if (spec == ModelSpec.REC_W600K_R50) {
            app.sourceFaceRepo.clearEmbeddingCache()
        }
        app.modelManager.deleteModel(spec)
    }

    // ==================== Source Faces Library ====================

    fun setSourceMode(mode: SourceMode) {
        _studio.update { it.copy(sourceMode = mode) }
    }

    fun toggleSourceSelection(sourceId: String, faceIndex: Int = 0) {
        _studio.update { st ->
            val current = st.selectedSources.toMutableList()
            val ref = SelectedSourceRef(sourceId, faceIndex)
            if (ref in current) current.remove(ref) else current.add(ref)
            st.copy(
                selectedSources = current,
                sourceMode = if (current.isNotEmpty()) SourceMode.SELECTED else st.sourceMode,
            )
        }
    }

    fun addCustomSource(uri: Uri) {
        viewModelScope.launch {
            try {
                val added = app.sourceFaceRepo.addCustomFromUri(uri)
                refreshSources()
                _studio.update { it.copy(message = "Přidán zdroj: ${added.name}") }
                if (app.modelManager.requiredModelsReady()) {
                    openSourceInspector(added)
                }
            } catch (t: Throwable) {
                _studio.update { it.copy(error = t.message ?: "Nepodařilo se přidat fotku.") }
            }
        }
    }

    fun deleteCustomSource(id: String) {
        app.sourceFaceRepo.deleteCustom(id)
        _studio.update { st ->
            st.copy(selectedSources = st.selectedSources.filterNot { it.sourceId == id })
        }
        refreshSources()
    }

    fun openSourceInspector(item: SourceFaceItem) {
        _inspector.value = SourceInspectorState(item = item, isLoading = true)
        viewModelScope.launch {
            try {
                val bmp = app.sourceFaceRepo.loadBitmap(item, maxDim = 960)
                if (!app.modelManager.requiredModelsReady()) {
                    _inspector.value = SourceInspectorState(
                        item = item,
                        bitmap = bmp,
                        isLoading = false,
                        error = "Pro detekci obličejů nejprve stáhni povinné AI modely.",
                    )
                    return@launch
                }
                val (_, faces) = app.sourceFaceRepo.detectFacesInSource(item, settings.value.aiBackend)
                _inspector.value = SourceInspectorState(
                    item = item,
                    bitmap = bmp,
                    faces = faces,
                    isLoading = false,
                )
            } catch (t: Throwable) {
                _inspector.value = SourceInspectorState(
                    item = item,
                    isLoading = false,
                    error = t.message ?: "Detekce selhala.",
                )
            }
        }
    }

    fun closeSourceInspector() {
        _inspector.value = null
    }

    // ==================== Target Media & Studio ====================

    fun loadTargetMedia(uri: Uri) {
        viewModelScope.launch {
            try {
                val ctx = getApplication<Application>()
                val name = MediaRepository.getDisplayName(ctx, uri)
                val isVideo = MediaRepository.isVideoUri(ctx, uri)
                if (isVideo) {
                    val info = withContext(Dispatchers.IO) { MediaRepository.probeVideo(ctx, uri) }
                    val frame = withContext(Dispatchers.IO) { MediaRepository.extractVideoFrame(ctx, uri, 0L) }
                    _studio.value = _studio.value.copy(
                        mediaUri = uri,
                        mediaName = name,
                        isVideo = true,
                        videoInfo = info,
                        videoScrubMs = 0L,
                        baseBitmap = frame,
                        previewBitmap = null,
                        showingPreview = false,
                        detectedFaces = emptyList(),
                        selectedTargetFaces = emptySet(),
                        outputImageBitmap = null,
                        outputImageFile = null,
                        error = null,
                    )
                } else {
                    val bmp = withContext(Dispatchers.IO) {
                        MediaRepository.decodeBitmapFromUri(ctx, uri, maxDim = 1600)
                    } ?: error("Obrázek se nepodařilo načíst.")
                    _studio.value = _studio.value.copy(
                        mediaUri = uri,
                        mediaName = name,
                        isVideo = false,
                        videoInfo = null,
                        videoScrubMs = 0L,
                        baseBitmap = bmp,
                        previewBitmap = null,
                        showingPreview = false,
                        detectedFaces = emptyList(),
                        selectedTargetFaces = emptySet(),
                        outputImageBitmap = null,
                        outputImageFile = null,
                        error = null,
                    )
                }
                if (app.modelManager.requiredModelsReady()) {
                    detectTargetFaces()
                }
            } catch (t: Throwable) {
                _studio.update { it.copy(error = t.message ?: "Soubor nelze načíst.") }
            }
        }
    }

    fun clearTargetMedia() {
        VideoJobBus.reset()
        _studio.update {
            StudioUiState(
                sourceMode = it.sourceMode,
                selectedSources = it.selectedSources,
            )
        }
    }

    fun setVideoScrubMs(ms: Long) {
        _studio.update { it.copy(videoScrubMs = ms) }
    }

    fun detectTargetFaces() {
        val st = _studio.value
        val uri = st.mediaUri ?: return
        if (!app.modelManager.requiredModelsReady()) {
            _studio.update { it.copy(error = "Nejprve stáhni povinné AI modely v záložce HW & Modely.") }
            return
        }
        viewModelScope.launch {
            _studio.update { it.copy(isDetecting = true, showingPreview = false, error = null) }
            try {
                val ctx = getApplication<Application>()
                val frame = if (st.isVideo) {
                    withContext(Dispatchers.IO) {
                        MediaRepository.extractVideoFrame(ctx, uri, st.videoScrubMs)
                    } ?: error("Nelze načíst snímek z videa.")
                } else {
                    st.baseBitmap ?: withContext(Dispatchers.IO) {
                        MediaRepository.decodeBitmapFromUri(ctx, uri, maxDim = 1600)
                    } ?: error("Obrázek není načten.")
                }
                val s = settings.value.forMedia(st.isVideo)
                val faces = app.faceEngine.detectFaces(
                    bitmap = frame,
                    detSize = s.detSize,
                    detThresh = s.detThresh,
                    backend = s.aiBackend,
                )
                _studio.update {
                    it.copy(
                        baseBitmap = frame,
                        detectedFaces = faces,
                        selectedTargetFaces = faces.map { f -> f.index }.toSet(),
                        isDetecting = false,
                    )
                }
            } catch (t: Throwable) {
                android.util.Log.e("KirkifyORT", "detectTargetFaces failed", t)
                _studio.update { it.copy(isDetecting = false, error = t.message ?: "Detekce selhala.") }
            }
        }
    }

    fun toggleSwapAll(enabled: Boolean) {
        _studio.update { it.copy(swapAllFaces = enabled) }
    }

    fun toggleTargetFace(index: Int) {
        _studio.update { st ->
            if (st.swapAllFaces) {
                val next = st.selectedTargetFaces.toMutableSet().apply { remove(index) }
                st.copy(swapAllFaces = false, selectedTargetFaces = next)
            } else {
                val next = st.selectedTargetFaces.toMutableSet()
                if (index in next) next.remove(index) else next.add(index)
                st.copy(selectedTargetFaces = next)
            }
        }
    }

    fun backToDetectionView() {
        _studio.update { it.copy(showingPreview = false) }
    }

    fun runPreviewSwap() {
        val st = _studio.value
        val frame = st.baseBitmap ?: return
        if (!app.modelManager.requiredModelsReady()) {
            _studio.update { it.copy(error = "Nejprve stáhni povinné AI modely.") }
            return
        }
        viewModelScope.launch {
            _studio.update { it.copy(isGeneratingPreview = true, error = null) }
            try {
                val s = settings.value.forMedia(st.isVideo)
                val t0 = System.nanoTime()
                val (srcEmb, srcLabel) = app.sourceFaceRepo.resolveSourceEmbedding(
                    st.sourceMode, st.selectedSources, s.aiBackend
                )
                val opts = buildSwapOptions(st, s)
                val (swapped, count) = app.faceEngine.swapFaces(frame, srcEmb, opts, s.aiBackend)
                val elapsedMs = ((System.nanoTime() - t0) / 1_000_000L)
                _studio.update {
                    it.copy(
                        previewBitmap = swapped,
                        showingPreview = true,
                        previewMeta = "$count obličej(ů) • ${elapsedMs} ms • $srcLabel",
                        isGeneratingPreview = false,
                    )
                }
            } catch (t: Throwable) {
                android.util.Log.e("KirkifyORT", "runPreviewSwap failed", t)
                _studio.update { it.copy(isGeneratingPreview = false, error = t.message ?: "Preview selhal.") }
            }
        }
    }

    fun startKirkify() {
        val st = _studio.value
        val uri = st.mediaUri ?: return
        if (!app.modelManager.requiredModelsReady()) {
            _studio.update { it.copy(error = "Nejprve stáhni povinné AI modely.") }
            return
        }
        if (st.isVideo) {
            startVideoRender(uri, st)
        } else {
            startImageRender(st)
        }
    }

    private fun startImageRender(st: StudioUiState) {
        val frame = st.baseBitmap ?: return
        viewModelScope.launch {
            _studio.update { it.copy(isRenderingImage = true, error = null, outputImageBitmap = null) }
            try {
                val ctx = getApplication<Application>()
                val s = settings.value.forMedia(st.isVideo)
                val (srcEmb, srcLabel) = app.sourceFaceRepo.resolveSourceEmbedding(
                    st.sourceMode, st.selectedSources, s.aiBackend
                )
                val opts = buildSwapOptions(st, s)
                val (swapped, count) = app.faceEngine.swapFaces(frame, srcEmb, opts, s.aiBackend)
                val cacheFile = withContext(Dispatchers.IO) {
                    MediaRepository.writeBitmapToCache(ctx, swapped, "kirkify_${System.currentTimeMillis()}.png")
                }
                MediaRepository.saveBitmapToGallery(ctx, swapped, st.mediaName)
                _studio.update {
                    it.copy(
                        outputImageBitmap = swapped,
                        outputImageFile = cacheFile,
                        isRenderingImage = false,
                        message = "Hotovo & uloženo do Galerie ($count obličej(ů) • $srcLabel)",
                    )
                }
            } catch (t: Throwable) {
                _studio.update { it.copy(isRenderingImage = false, error = t.message ?: "Render selhal.") }
            }
        }
    }

    private fun startVideoRender(uri: Uri, st: StudioUiState) {
        viewModelScope.launch {
            try {
                val s = settings.value.forMedia(st.isVideo)
                val (srcEmb, srcLabel) = app.sourceFaceRepo.resolveSourceEmbedding(
                    st.sourceMode, st.selectedSources, s.aiBackend
                )
                val targetEmbeddings = if (!st.swapAllFaces && st.selectedTargetFaces.isNotEmpty()) {
                    st.detectedFaces
                        .filter { it.index in st.selectedTargetFaces && it.embedding != null }
                        .mapNotNull { it.embedding }
                } else emptyList()

                val opts = buildSwapOptions(st, s).copy(targetEmbeddings = targetEmbeddings)
                VideoProcessingService.start(
                    getApplication(),
                    VideoJobBus.Request(
                        inputUri = uri,
                        fileName = st.mediaName,
                        sourceEmbedding = srcEmb,
                        sourceLabel = srcLabel,
                        options = opts,
                        backend = s.aiBackend,
                    ),
                )
            } catch (t: Throwable) {
                _studio.update { it.copy(error = t.message ?: "Nelze spustit render videa.") }
            }
        }
    }

    fun cancelVideoRender() {
        VideoProcessingService.cancel(getApplication())
    }

    fun shareOutput(file: File, mimeType: String) {
        MediaRepository.shareFile(getApplication(), file, mimeType)
    }

    private fun buildSwapOptions(st: StudioUiState, s: AppSettings): SwapOptions = SwapOptions(
        useEnhancer = s.useEnhancer,
        enhancerBlend = s.enhancerBlend,
        maskFeather = s.maskFeather,
        colorMatch = s.colorMatch,
        detSize = s.detSize,
        detThresh = s.detThresh,
        turboVideo = s.turboVideo,
        frameStep = s.frameStep,
        videoBitrateMbps = s.videoBitrateMbps,
        swapAllFaces = st.swapAllFaces,
        selectedFaceIndices = st.selectedTargetFaces,
        similarityThresh = s.similarityThresh,
    )
}
