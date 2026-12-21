package xyz.nexpid.kirkify.service

import android.Manifest
import android.content.pm.PackageManager
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import xyz.nexpid.kirkify.KirkifyApp
import xyz.nexpid.kirkify.MainActivity
import xyz.nexpid.kirkify.R
import xyz.nexpid.kirkify.data.MediaRepository
import xyz.nexpid.kirkify.engine.AiBackend
import xyz.nexpid.kirkify.engine.SwapOptions
import xyz.nexpid.kirkify.video.MediaCodecVideoProcessor
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.cancel
import java.io.File

enum class VideoJobStatus { IDLE, RUNNING, COMPLETED, FAILED, CANCELLED }

data class VideoJobState(
    val status: VideoJobStatus = VideoJobStatus.IDLE,
    val progress: Float = 0f,
    val processedFrames: Int = 0,
    val totalFrames: Int = 0,
    val facesSwapped: Int = 0,
    val fpsSpeed: Float = 0f,
    val etaSeconds: Float = 0f,
    val lastPreview: Bitmap? = null,
    val outputFile: File? = null,
    val gallerySaved: Boolean = false,
    val encoderName: String = "",
    val decoderName: String = "",
    val aiBackend: String = "",
    val timings: String = "",
    val sourceLabel: String = "",
    val fileName: String = "",
    val error: String? = null,
)

/** Shared in-memory request + state bridge between ViewModel and ForegroundService. */
object VideoJobBus {
    data class Request(
        val inputUri: Uri,
        val fileName: String,
        val sourceEmbedding: FloatArray,
        val sourceLabel: String,
        val options: SwapOptions,
        val backend: AiBackend,
    )

    var pendingRequest: Request? = null

    private val _state = MutableStateFlow(VideoJobState())
    val state: StateFlow<VideoJobState> = _state.asStateFlow()

    fun publish(next: VideoJobState) {
        _state.value = next
    }

    fun reset() {
        _state.value = VideoJobState()
    }
}

class VideoProcessingService : Service() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var job: Job? = null
    private var timedOut = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_CANCEL) {
            if (job == null) stopSelf() else job?.cancel()
            return START_NOT_STICKY
        }

        if (job != null) return START_NOT_STICKY
        val req = VideoJobBus.pendingRequest
        if (req == null) {
            stopSelf()
            return START_NOT_STICKY
        }
        VideoJobBus.pendingRequest = null

        val notif = buildNotification("Připravuji video…", 0, indeterminate = true)
        try {
            when {
                Build.VERSION.SDK_INT >= 35 -> startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING)
                Build.VERSION.SDK_INT >= 29 -> startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
                else -> startForeground(NOTIF_ID, notif)
            }
        } catch (e: RuntimeException) {
            VideoJobBus.publish(VideoJobState(status = VideoJobStatus.FAILED, error = e.message ?: "Službu nelze spustit."))
            stopSelf()
            return START_NOT_STICKY
        }

        val app = application as KirkifyApp
        val outFile = File(File(cacheDir, "outputs").apply { mkdirs() }, "kirkify_${System.currentTimeMillis()}.mp4")

        val pm = getSystemService(PowerManager::class.java)
        val wakeLock = runCatching {
            pm?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Kirkify::VideoRender")?.apply {
                setReferenceCounted(false)
                acquire(60 * 60 * 1000L) // max 60 min safety timeout
            }
        }.getOrNull()

        timedOut = false
        job = scope.launch {
            try {
                var keptPreview: Bitmap? = null
                val finalProg = MediaCodecVideoProcessor.process(
                    context = applicationContext,
                    inputUri = req.inputUri,
                    outputFile = outFile,
                    engine = app.faceEngine,
                    sourceEmbedding = req.sourceEmbedding,
                    options = req.options,
                    backend = req.backend,
                    onProgress = { prog ->
                        // Keep the last rendered preview frame visible until a newer one arrives
                        if (prog.previewFrame != null) keptPreview = prog.previewFrame
                        VideoJobBus.publish(
                            VideoJobState(
                                status = VideoJobStatus.RUNNING,
                                progress = prog.progress,
                                processedFrames = prog.processedFrames,
                                totalFrames = prog.totalFrames,
                                facesSwapped = prog.facesSwapped,
                                fpsSpeed = prog.fpsSpeed,
                                etaSeconds = prog.etaSeconds,
                                lastPreview = keptPreview,
                                encoderName = prog.encoderName,
                                decoderName = prog.decoderName,
                                aiBackend = prog.aiBackend,
                                timings = prog.timings,
                                sourceLabel = req.sourceLabel,
                                fileName = req.fileName,
                            )
                        )
                        val pct = (prog.progress * 100).toInt()
                        updateNotification(
                            "Snímky ${prog.processedFrames}/${prog.totalFrames.takeIf { it > 0 } ?: "?"} • ${"%.1f".format(prog.fpsSpeed)} FPS",
                            pct,
                            indeterminate = prog.totalFrames == 0,
                        )
                    },
                )

                val saved = try {
                    MediaRepository.saveVideoFileToGallery(applicationContext, outFile, req.fileName)
                    true
                } catch (cancel: CancellationException) {
                    throw cancel
                } catch (_: Exception) {
                    false
                }

                VideoJobBus.publish(
                    VideoJobState(
                        status = VideoJobStatus.COMPLETED,
                        progress = 1f,
                        processedFrames = finalProg.processedFrames,
                        totalFrames = finalProg.totalFrames,
                        facesSwapped = finalProg.facesSwapped,
                        fpsSpeed = finalProg.fpsSpeed,
                        outputFile = outFile,
                        gallerySaved = saved,
                        encoderName = finalProg.encoderName,
                        decoderName = finalProg.decoderName,
                        aiBackend = finalProg.aiBackend,
                        timings = finalProg.timings,
                        sourceLabel = req.sourceLabel,
                        fileName = req.fileName,
                    )
                )
            } catch (_: CancellationException) {
                outFile.delete()
                VideoJobBus.publish(
                    VideoJobBus.state.value.copy(
                        status = VideoJobStatus.CANCELLED,
                        error = if (timedOut) "Vypršel časový limit Androidu pro zpracování videa." else "Zrušeno uživatelem.",
                    )
                )
            } catch (t: Throwable) {
                VideoJobBus.publish(
                    VideoJobBus.state.value.copy(
                        status = VideoJobStatus.FAILED,
                        error = t.message ?: "Zpracování videa selhalo.",
                    )
                )
            } finally {
                runCatching { if (wakeLock?.isHeld == true) wakeLock.release() }
                job = null
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
        }
        return START_NOT_STICKY
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        timedOut = true
        job?.cancel()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        scope.cancel()
        super.onDestroy()
    }

    private fun ensureNotificationChannel() {
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.notif_channel_video),
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = getString(R.string.notif_channel_video_desc)
        }
        getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
    }

    private fun buildNotification(text: String, progress: Int, indeterminate: Boolean) =
        NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_launcher_foreground)
            .setContentTitle("Kirkify render videa")
            .setContentText(text)
            .setOngoing(true)
            .setProgress(100, progress, indeterminate)
            .setContentIntent(
                PendingIntent.getActivity(
                    this,
                    0,
                    Intent(this, MainActivity::class.java),
                    PendingIntent.FLAG_IMMUTABLE,
                )
            )
            .addAction(
                0,
                "Zrušit",
                PendingIntent.getService(
                    this,
                    1,
                    Intent(this, VideoProcessingService::class.java).setAction(ACTION_CANCEL),
                    PendingIntent.FLAG_IMMUTABLE,
                ),
            )
            .build()

    private fun updateNotification(text: String, progress: Int, indeterminate: Boolean) {
        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) return
        val nm = getSystemService(NotificationManager::class.java)
        nm.notify(NOTIF_ID, buildNotification(text, progress, indeterminate))
    }

    companion object {
        private const val CHANNEL_ID = "kirkify_video_channel"
        private const val NOTIF_ID = 4201
        const val ACTION_CANCEL = "xyz.nexpid.kirkify.CANCEL_VIDEO"

        fun start(context: Context, request: VideoJobBus.Request) {
            check(VideoJobBus.state.value.status != VideoJobStatus.RUNNING) { "Video se již zpracovává." }
            VideoJobBus.pendingRequest = request
            VideoJobBus.publish(VideoJobState(
                status = VideoJobStatus.RUNNING,
                fileName = request.fileName,
                sourceLabel = request.sourceLabel,
            ))
            val intent = Intent(context, VideoProcessingService::class.java)
            try {
                checkNotNull(context.startForegroundService(intent)) { "Službu nelze spustit." }
            } catch (failure: RuntimeException) {
                VideoJobBus.pendingRequest = null
                VideoJobBus.reset()
                throw failure
            }
        }

        fun cancel(context: Context) {
            val intent = Intent(context, VideoProcessingService::class.java).setAction(ACTION_CANCEL)
            context.startService(intent)
        }
    }
}
