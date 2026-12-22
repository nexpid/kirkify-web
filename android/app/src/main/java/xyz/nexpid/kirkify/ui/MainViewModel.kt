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
import xyz.nexpid.kirkify.engine.BenchmarkState
import xyz.nexpid.kirkify.engine.DetectedFace
import xyz.nexpid.kirkify.engine.QualityPreset
import xyz.nexpid.kirkify.engine.SwapOptions
import xyz.nexpid.kirkify.service.VideoJobBus
import xyz.nexpid.kirkify.service.VideoJobState
import xyz.nexpid.kirkify.service.VideoJobStatus
import xyz.nexpid.kirkify.service.VideoProcessingService
import xyz.nexpid.kirkify.ui.theme.ThemeMode
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

data class DetectionSettings(val size: Int, val threshold: Float)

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
    val detectionSettings: DetectionSettings? = null,
    val frameTimeMs: Long = 0L,
    val isPreparingVideo: Boolean = false,
    val swapAllFaces: Boolean = true,
    val selectedTargetFaces: Set<Int> = emptySet(),
    val isDetecting: Boolean = false,
    val isGeneratingPreview: Boolean = false,
    val isRenderingImage: Boolean = false,
    val outputImageBitmap: Bitmap? = null,
    val outputImageFile: File? = null,
    val imageSaved: Boolean = false,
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

    private val photoCache = PhotoRenderCache<Bitmap>()
    private var mediaJob: Job? = null
    private var detectionJob: Job? = null
    private var previewJob: Job? = null
    private var inspectorJob: Job? = null

    private val _studio = MutableStateFlow(StudioUiState())
    val studio: StateFlow<StudioUiState> = _studio.asStateFlow()

    private val _customSources = MutableStateFlow<List<SourceFaceItem>>(emptyList())
    val customSources: StateFlow<List<SourceFaceItem>> = _customSources.asStateFlow()

    private val _builtinSources = MutableStateFlow<List<SourceFaceItem>>(emptyList())
    val builtinSources: StateFlow<List<SourceFaceItem>> = _builtinSources.asStateFlow()

    private val _inspector = MutableStateFlow<SourceInspectorState?>(null)
    val inspector: StateFlow<SourceInspectorState?> = _inspector.asStateFlow()

    val activeBackend: StateFlow<String> = app.faceEngine.activeBackendState
    private val _benchmark = MutableStateFlow(BenchmarkState())
    val benchmark = _benchmark.asStateFlow()
    private var benchmarkJob: Job? = null

    fun startBenchmark() {
        val current = studio.value
        if (benchmarkJob?.isActive == true || videoJobState.value.status == VideoJobStatus.RUNNING ||
            current.isPreparingVideo || current.isRenderingImage || current.isGeneratingPreview || current.isDetecting
        ) return
        _benchmark.value = BenchmarkState(running = AiBackend.CPU)
        app.faceEngine.setCpuThreads(settings.value.cpuThreads)
        benchmarkJob = viewModelScope.launch {
            try {
                app.faceEngine.benchmark { _benchmark.value = it }
            } catch (cancel: CancellationException) {
                _benchmark.value = BenchmarkState(message = "Test zastaven.")
                throw cancel
            } catch (e: Exception) {
                _benchmark.value = BenchmarkState(message = e.message ?: "Test se nezdařil.")
            }
        }
    }

    fun cancelBenchmark() {
        benchmarkJob?.cancel()
    }

    init {
        refreshSources()
        viewModelScope.launch {
            settings.map { it.cpuThreads }.distinctUntilChanged().collect { threads ->
                app.faceEngine.setCpuThreads(threads)
            }
        }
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
            photoCache.clear()
            app.settingsStore.update { it.copy(aiBackend = backend) }
            if (VideoJobBus.state.value.status != VideoJobStatus.RUNNING) {
                app.faceEngine.unload()
            }
        }
    }

    fun setCpuThreads(threads: Int) {
        viewModelScope.launch {
            photoCache.clear()
            app.faceEngine.setCpuThreads(threads)
            app.settingsStore.update { it.copy(cpuThreads = threads) }
            if (VideoJobBus.state.value.status != VideoJobStatus.RUNNING) {
                app.faceEngine.unload()
            }
        }
    }

    fun applyQualityPreset(preset: QualityPreset) {
        viewModelScope.launch {
            app.settingsStore.update {
                it.copy(
                    qualityPreset = preset,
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
    fun downloadRecommendedModels(requiredOnly: Boolean = false) = app.modelManager.downloadRecommended(requiredOnly)
    fun cancelModelDownload(spec: ModelSpec) = app.modelManager.cancelDownload(spec)
    fun deleteModel(spec: ModelSpec) = viewModelScope.launch {
        if (_benchmark.value.running != null || videoJobState.value.status == VideoJobStatus.RUNNING ||
            studio.value.isPreparingVideo || studio.value.isRenderingImage || studio.value.isGeneratingPreview
        ) return@launch
        if (spec == ModelSpec.INSWAPPER_128) _benchmark.value = BenchmarkState()
        photoCache.clear()
        app.faceEngine.unload()
        if (spec == ModelSpec.INSWAPPER_128) app.faceEngine.discardCandidate()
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

    fun deleteCustomSource(id: String) = viewModelScope.launch {
        app.sourceFaceRepo.deleteCustom(id)
        _studio.update { st ->
            st.copy(selectedSources = st.selectedSources.filterNot { it.sourceId == id })
        }
        refreshSources()
    }

    fun openSourceInspector(item: SourceFaceItem) {
        inspectorJob?.cancel()
        _inspector.value = SourceInspectorState(item = item, isLoading = true)
        inspectorJob = viewModelScope.launch {
            try {
                if (!app.modelManager.requiredModelsReady()) {
                    val bmp = app.sourceFaceRepo.loadBitmap(item, maxDim = 960)
                    _inspector.value = SourceInspectorState(
                        item = item,
                        bitmap = bmp,
                        isLoading = false,
                        error = "Pro detekci obličejů nejprve stáhni povinné AI modely.",
                    )
                    return@launch
                }
                val (bmp, faces) = app.sourceFaceRepo.detectFacesInSource(item, settings.value.aiBackend)
                _inspector.value = SourceInspectorState(
                    item = item,
                    bitmap = bmp,
                    faces = faces,
                    isLoading = false,
                )
            } catch (cancel: CancellationException) {
                throw cancel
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
        inspectorJob?.cancel()
        _inspector.value = null
    }

    // ==================== Target Media & Studio ====================

    private fun cancelMediaWork() {
        mediaJob?.cancel()
        detectionJob?.cancel()
        previewJob?.cancel()
        photoCache.clear()
        _studio.update { it.copy(isDetecting = false, isGeneratingPreview = false) }
    }

    fun loadTargetMedia(uri: Uri) {
        cancelMediaWork()
        mediaJob = viewModelScope.launch {
            try {
                val ctx = getApplication<Application>()
                val (name, info, frame) = withContext(Dispatchers.IO) {
                    val displayName = MediaRepository.getDisplayName(ctx, uri)
                    if (MediaRepository.isVideoUri(ctx, uri)) {
                        val (video, first) = MediaRepository.openVideo(ctx, uri)
                        Triple(displayName, video, first)
                    } else {
                        val image = MediaRepository.decodeBitmapFromUri(ctx, uri, maxDim = 1600)
                            ?: error("Obrázek se nepodařilo načíst.")
                        Triple(displayName, null, image)
                    }
                }
                detectionJob?.cancel()
                previewJob?.cancel()
                _studio.update {
                    StudioUiState(
                        mediaUri = uri,
                        mediaName = name,
                        isVideo = info != null,
                        videoInfo = info,
                        baseBitmap = frame,
                        sourceMode = it.sourceMode,
                        selectedSources = it.selectedSources,
                        swapAllFaces = it.swapAllFaces,
                    )
                }
                if (app.modelManager.requiredModelsReady()) detectTargetFaces()
            } catch (cancel: CancellationException) {
                throw cancel
            } catch (t: Throwable) {
                _studio.update { it.copy(error = t.message ?: "Soubor nelze načíst.") }
            }
        }
    }

    fun clearTargetMedia() {
        cancelMediaWork()
        if (videoJobState.value.status != VideoJobStatus.RUNNING) VideoJobBus.reset()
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
        detectionJob?.cancel()
        previewJob?.cancel()
        photoCache.clear()
        detectionJob = viewModelScope.launch {
            _studio.update { it.copy(isDetecting = true, isGeneratingPreview = false, showingPreview = false, error = null) }
            try {
                val ctx = getApplication<Application>()
                val frame = if (st.baseBitmap != null && st.frameTimeMs == st.videoScrubMs) {
                    st.baseBitmap
                } else if (st.isVideo) {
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
                    identify = false,
                )
                _studio.update {
                    it.copy(
                        baseBitmap = frame,
                        detectedFaces = faces,
                        detectionSettings = DetectionSettings(s.detSize, s.detThresh),
                        frameTimeMs = st.videoScrubMs,
                        previewBitmap = null,
                        selectedTargetFaces = faces.map { f -> f.index }.toSet(),
                        isDetecting = false,
                    )
                }
            } catch (cancel: CancellationException) {
                throw cancel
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

    private suspend fun renderPhoto(
        st: StudioUiState,
        frame: Bitmap,
        source: FloatArray,
        settings: AppSettings,
    ): Pair<Bitmap, Int> {
        val opts = buildSwapOptions(st, settings)
        val detection = DetectionSettings(opts.detSize, opts.detThresh)
        val known = st.detectedFaces.takeIf { st.detectionSettings == detection }
        return photoCache.render(
            frame, frame.generationId, opts, settings.aiBackend,
            opts.useEnhancer && app.modelManager.isInstalled(ModelSpec.GFPGAN_1_4_FP16), source,
        ) {
            app.faceEngine.swapFaces(frame, source, opts, settings.aiBackend, knownFaces = known)
        }
    }

    fun runPreviewSwap() {
        val st = _studio.value
        val frame = st.baseBitmap ?: return
        if (!app.modelManager.requiredModelsReady()) {
            _studio.update { it.copy(error = "Nejprve stáhni povinné AI modely.") }
            return
        }
        previewJob?.cancel()
        previewJob = viewModelScope.launch {
            _studio.update { it.copy(isGeneratingPreview = true, error = null) }
            try {
                val s = settings.value.forMedia(st.isVideo)
                val t0 = System.nanoTime()
                val (srcEmb, srcLabel) = app.sourceFaceRepo.resolveSourceEmbedding(
                    st.sourceMode, st.selectedSources, s.aiBackend
                )
                val (swapped, count) = renderPhoto(st, frame, srcEmb, s)
                val elapsedMs = ((System.nanoTime() - t0) / 1_000_000L)
                _studio.update {
                    it.copy(
                        previewBitmap = swapped,
                        showingPreview = true,
                        previewMeta = "$count obličej(ů) • ${elapsedMs} ms • $srcLabel",
                        isGeneratingPreview = false,
                    )
                }
            } catch (cancel: CancellationException) {
                throw cancel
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
        if (st.isRenderingImage || st.isPreparingVideo || st.isDetecting || st.isGeneratingPreview ||
            _benchmark.value.running != null || videoJobState.value.status == VideoJobStatus.RUNNING
        ) return
        if (!st.swapAllFaces && st.selectedTargetFaces.isEmpty()) {
            _studio.update { it.copy(error = "Vyber alespoň jeden obličej nebo zapni výměnu všech.") }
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
                val (swapped, count) = renderPhoto(st, frame, srcEmb, s)
                val cacheFile = withContext(Dispatchers.IO) {
                    MediaRepository.writeBitmapToCache(ctx, swapped, "kirkify_${System.currentTimeMillis()}.png")
                }
                val saved = try {
                    MediaRepository.savePngToGallery(ctx, cacheFile, st.mediaName)
                    true
                } catch (cancel: CancellationException) {
                    throw cancel
                } catch (_: Exception) {
                    false
                }
                _studio.update {
                    if (it.baseBitmap !== frame) return@update it
                    it.copy(
                        outputImageBitmap = swapped,
                        outputImageFile = cacheFile,
                        imageSaved = saved,
                        isRenderingImage = false,
                        message = if (saved) "Uloženo do galerie ($count • $srcLabel)" else null,
                    )
                }
            } catch (cancel: CancellationException) {
                throw cancel
            } catch (t: Throwable) {
                _studio.update { if (it.baseBitmap !== frame) it else it.copy(isRenderingImage = false, error = t.message ?: "Render selhal.") }
            }
        }
    }

    private fun startVideoRender(uri: Uri, st: StudioUiState) {
        _studio.update { it.copy(isPreparingVideo = true) }
        viewModelScope.launch {
            try {
                val prefs = settings.value.forMedia(st.isVideo)
                app.faceEngine.setCpuThreads(prefs.cpuThreads)
                check(!prefs.useEnhancer || prefs.enhancerBlend <= 0f || app.modelManager.isInstalled(ModelSpec.GFPGAN_1_4_FP16)) {
                    "Stáhni GFPGAN v sekci Modely nebo vypni HD vylepšení."
                }
                val s = prefs.copy(aiBackend = app.faceEngine.videoBackend(prefs.aiBackend))
                val (srcEmb, srcLabel) = app.sourceFaceRepo.resolveSourceEmbedding(
                    st.sourceMode, st.selectedSources, s.aiBackend
                )
                val targetEmbeddings = if (!st.swapAllFaces && st.selectedTargetFaces.isNotEmpty()) {
                    val selected = st.detectedFaces.filter { it.index in st.selectedTargetFaces }
                    check(selected.isNotEmpty()) { "Vyber cílový obličej." }
                    app.faceEngine.identifyTargets(checkNotNull(st.baseBitmap), selected, s.aiBackend)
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
            } finally {
                _studio.update { it.copy(isPreparingVideo = false) }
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
        videoBitrateMbps = s.videoBitrateMbps,
        swapAllFaces = st.swapAllFaces,
        selectedFaceIndices = st.selectedTargetFaces,
        similarityThresh = s.similarityThresh,
    )
}
