package xyz.nexpid.kirkify.video

import android.content.Context
import androidx.core.graphics.createBitmap
import androidx.core.graphics.scale
import android.graphics.Bitmap
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import xyz.nexpid.kirkify.engine.AiBackend
import xyz.nexpid.kirkify.engine.OnnxFaceEngine
import xyz.nexpid.kirkify.engine.SwapOptions
import xyz.nexpid.kirkify.engine.FrameSample
import xyz.nexpid.kirkify.engine.FrameProfile
import xyz.nexpid.kirkify.engine.Stage
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class VideoProgress(
    val progress: Float,
    val processedFrames: Int,
    val totalFrames: Int,
    val facesSwapped: Int,
    val fpsSpeed: Float,
    val etaSeconds: Float,
    val previewFrame: Bitmap? = null,
    val encoderName: String = "",
    val decoderName: String = "",
    val aiBackend: String = "",
    val timings: String = "",
)

private data class DecodedFrame(
    val bitmap: Bitmap,
    val ptsUs: Long,
    val sample: FrameSample,
)

private data class SwappedFrame(
    val bitmap: Bitmap,
    val ptsUs: Long,
    val facesCount: Int,
    val sample: FrameSample,
    val backend: String,
    val nodes: String,
)

/**
 * 3-stage pipelined hardware-accelerated Android video pipeline:
 *   [HW MediaCodec Decoder + Fast YUV->ARGB] -> [OnnxFaceEngine (in-place)] -> [Fast ARGB->YUV + HW H.264 Encoder + MediaMuxer]
 * All 3 stages run concurrently with bounded Bitmap pooling and zero temp files on disk.
 */
object MediaCodecVideoProcessor {
    private const val CODEC_TIMEOUT_NS = 30_000_000_000L

    suspend fun process(
        context: Context,
        inputUri: Uri,
        outputFile: File,
        engine: OnnxFaceEngine,
        sourceEmbedding: FloatArray,
        options: SwapOptions,
        backend: AiBackend,
        onProgress: (VideoProgress) -> Unit,
    ): VideoProgress = withContext(Dispatchers.Default) {
        val extractor = MediaExtractor()
        var videoTrackIdx = -1
        var audioTrackIdx = -1
        var videoFormat: MediaFormat? = null
        var audioFormat: MediaFormat? = null

        var decoder: MediaCodec? = null
        var encoder: MediaCodec? = null
        var muxer: MediaMuxer? = null
        val csv = File(outputFile.parentFile, outputFile.nameWithoutExtension + ".csv")
        var writer: java.io.BufferedWriter? = null
        var completed = false

        try {
            extractor.setDataSource(context, inputUri, null)
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("video/") && videoTrackIdx == -1) {
                    videoTrackIdx = i
                    videoFormat = fmt
                } else if (mime.startsWith("audio/") && audioTrackIdx == -1) {
                    audioTrackIdx = i
                    audioFormat = fmt
                }
            }
            require(videoTrackIdx >= 0 && videoFormat != null) { "Video neobsahuje video stopu." }

            val vMime = videoFormat.getString(MediaFormat.KEY_MIME)!!
            val rawW = videoFormat.getInteger(MediaFormat.KEY_WIDTH)
            val rawH = videoFormat.getInteger(MediaFormat.KEY_HEIGHT)
            val rotation = if (videoFormat.containsKey(MediaFormat.KEY_ROTATION)) {
                Math.floorMod(videoFormat.getInteger(MediaFormat.KEY_ROTATION), 360)
            } else 0
            require(rotation % 90 == 0) { "Nepodporované otočení videa." }
            // Rotation is fused into YUV conversion, not delegated to the decoder.
            videoFormat.setInteger(MediaFormat.KEY_ROTATION, 0)
            val durationUs = if (videoFormat.containsKey(MediaFormat.KEY_DURATION)) {
                videoFormat.getLong(MediaFormat.KEY_DURATION)
            } else 0L
            val fps = if (videoFormat.containsKey(MediaFormat.KEY_FRAME_RATE)) {
                val fpsValue = runCatching { videoFormat.getFloat(MediaFormat.KEY_FRAME_RATE) }
                    .getOrElse { videoFormat.getInteger(MediaFormat.KEY_FRAME_RATE).toFloat() }
                fpsValue.takeIf { it.isFinite() && it > 0f }?.coerceIn(1f, 240f) ?: 30f
            } else 30f

            val (rotW, rotH) = if (rotation == 90 || rotation == 270) rawH to rawW else rawW to rawH
            val outW = rotW
            val outH = rotH
            require(outW > 0 && outH > 0) { "Neplatné rozměry videa." }
            require(outW % 2 == 0 && outH % 2 == 0) {
                "Enkodér YUV420 vyžaduje sudé rozměry. Video nebude oříznuto."
            }
            val estTotalFrames = if (durationUs > 0) {
                max(1, ((durationUs / 1_000_000.0 * fps)).roundToInt())
            } else 0

            // Bound the detector resolution independently of the encoded video.
            val videoOptions = options.copy(detSize = 640, colorMatch = true)

            // Configure HW Decoder
            extractor.selectTrack(videoTrackIdx)
            decoder = MediaCodec.createDecoderByType(vMime)
            videoFormat.setInteger(
                MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible,
            )
            decoder.configure(videoFormat, null, null, 0)
            decoder.start()
            val decName = decoder.name

            // Pre-load AI sessions BEFORE starting FPS/ETA timer so model load doesn't skew speed
            val needRec = !options.swapAllFaces && options.targetEmbeddings.isNotEmpty()
            engine.warmUp(
                backend = backend,
                needRecognition = needRec,
                useEnhancer = options.useEnhancer && options.enhancerBlend > 0f,
            )

            // Configure HW Encoder (H.264)
            encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            val encCaps = encoder.codecInfo.getCapabilitiesForType(MediaFormat.MIMETYPE_VIDEO_AVC)
            val (colorFormat, semiPlanar) = pickEncoderColorFormat(encCaps)
            val encFormat = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, outW, outH).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, colorFormat)
                setInteger(MediaFormat.KEY_BIT_RATE, options.videoBitrateMbps.coerceIn(2, 30) * 1_000_000)
                setInteger(MediaFormat.KEY_FRAME_RATE, max(1, (fps).roundToInt()))
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2)
            }
            encoder.configure(encFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            val encInFmt = runCatching { encoder.inputFormat }.getOrNull()
            val encStride = if (encInFmt != null && encInFmt.containsKey(MediaFormat.KEY_STRIDE)) {
                encInFmt.getInteger(MediaFormat.KEY_STRIDE).coerceAtLeast(outW)
            } else outW
            val encSliceHeight = if (encInFmt != null && encInFmt.containsKey(MediaFormat.KEY_SLICE_HEIGHT)) {
                encInFmt.getInteger(MediaFormat.KEY_SLICE_HEIGHT).coerceAtLeast(outH)
            } else outH
            encoder.start()
            val encName = encoder.name

            outputFile.parentFile?.mkdirs()
            if (outputFile.exists()) outputFile.delete()
            muxer = MediaMuxer(outputFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            var muxerVideoTrack = -1
            var muxerAudioTrack = -1
            var muxerStarted = false

            var writtenPackets = 0
            var processedFrames = 0
            var facesSwapped = 0
            writer = csv.bufferedWriter()
            val profile = FrameProfile(writer)
            val runtime = engine.runtimeInfo()
            android.util.Log.i("KirkifyORT", "$runtime • $decName → $encName • ${outW}x$outH")
            val startNs = System.nanoTime()

            // Limit the pool on low-memory devices and 4K footage. Two frames still allow
            // the decoder or encoder to overlap inference without dropping any frames.
            val poolSize = framePoolSize(rotW, rotH, Runtime.getRuntime().maxMemory())
            val freePool = Channel<Bitmap>(capacity = poolSize)
            repeat(poolSize) {
                freePool.trySend(createBitmap(outW, outH))
            }
            val aiChannel = Channel<DecodedFrame>(capacity = 2)
            val encodeChannel = Channel<SwappedFrame>(capacity = 2)

            val activeDecoder = decoder
            val activeEncoder = encoder
            val activeMuxer = muxer

            coroutineScope {
                // Stage 1: HW Decode + fast YUV->ARGB (overlaps with AI & Encode)
                val decodeJob = launch(Dispatchers.Default) {
                    val decInfo = MediaCodec.BufferInfo()
                    val decScratch = YuvScratch()
                    var inputDone = false
                    var decodeDone = false
                    var lastActivity = System.nanoTime()
                    var decodeStart = lastActivity

                    try {
                        while (!decodeDone) {
                            currentCoroutineContext().ensureActive()

                            check(System.nanoTime() - lastActivity < CODEC_TIMEOUT_NS) { "Dekodér neodpovídá." }
                            if (!inputDone) {
                                val inIdx = activeDecoder.dequeueInputBuffer(5_000L)
                                if (inIdx >= 0) {
                                    lastActivity = System.nanoTime()
                                    val inBuf = activeDecoder.getInputBuffer(inIdx)!!
                                    val sampleSize = extractor.readSampleData(inBuf, 0)
                                    if (sampleSize < 0) {
                                        activeDecoder.queueInputBuffer(
                                            inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM
                                        )
                                        inputDone = true
                                    } else {
                                        activeDecoder.queueInputBuffer(
                                            inIdx, 0, sampleSize, extractor.sampleTime, 0
                                        )
                                        extractor.advance()
                                    }
                                }
                            }

                            val outIdx = activeDecoder.dequeueOutputBuffer(decInfo, 5_000L)
                            if (outIdx >= 0) {
                                val isEos = (decInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                                try {
                                    if (decInfo.size > 0) {
                                        val sample = FrameSample()
                                        sample.since(Stage.DECODE, decodeStart)
                                        val pooled = freePool.receive()
                                        val conversion = System.nanoTime()
                                        val image = checkNotNull(activeDecoder.getOutputImage(outIdx)) {
                                            "Dekodér $decName neposkytl snímek YUV."
                                        }
                                        image.use {
                                            val crop = it.cropRect
                                            check(crop.width() == rawW && crop.height() == rawH) {
                                                "Rozměry dekódovaného snímku se změnily. Video nelze uložit beze změny rozlišení."
                                            }
                                            YuvUtils.imageToBitmap(it, rotation, pooled, decScratch)
                                        }
                                        sample.since(Stage.CONVERT, conversion)
                                        aiChannel.send(DecodedFrame(pooled, decInfo.presentationTimeUs, sample))
                                        decodeStart = System.nanoTime()
                                    }
                                } finally {
                                    activeDecoder.releaseOutputBuffer(outIdx, false)
                                }
                                lastActivity = System.nanoTime()
                                if (isEos) decodeDone = true
                            }
                        }
                    } finally {
                        aiChannel.close()
                    }
                }

                // Stage 2: ONNX Face Swap (mutates pooled Bitmap in-place, zero full-frame copy)
                val aiJob = launch(Dispatchers.Default) {
                    try {
                        for (frame in aiChannel) {
                            currentCoroutineContext().ensureActive()
                            val (swapped, count) = engine.swapFaces(
                                bitmap = frame.bitmap,
                                sourceEmbedding = sourceEmbedding,
                                options = videoOptions,
                                backend = backend,
                                mutateInPlace = true,
                                video = frame.sample,
                            )
                            encodeChannel.send(SwappedFrame(swapped, frame.ptsUs, count, frame.sample,
                                engine.activeBackendReport, engine.swapNodes))
                        }
                    } finally {
                        encodeChannel.close()
                    }
                }

                // Stage 3: Fast ARGB->YUV + HW H.264 Encode + Muxer
                val encodeJob = launch(Dispatchers.Default) {
                    val encInfo = MediaCodec.BufferInfo()
                    val encScratch = YuvScratch()
                    var encodeDone = false
                    var lastPtsUs = 0L
                    var lastEmitNs = 0L
                    var lastPreviewNs = 0L
                    // Video packets can arrive later or in a different order. Attribute mux work by PTS.
                    val pending = HashMap<Long, SwappedFrame>()

                    suspend fun drainEncoder(endOfStream: Boolean) {
                        var lastOutput = System.nanoTime()
                        while (!encodeDone) {
                            currentCoroutineContext().ensureActive()
                            check(System.nanoTime() - lastOutput < CODEC_TIMEOUT_NS) { "Enkodér nedokončil video." }
                            val pollStart = System.nanoTime()
                            val outIdx = activeEncoder.dequeueOutputBuffer(
                                encInfo, if (endOfStream) 10_000L else 0L
                            )
                            when {
                                outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                                    if (!endOfStream) return
                                }
                                outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                                    check(!muxerStarted) { "Muxer již běží." }
                                    muxerVideoTrack = activeMuxer.addTrack(activeEncoder.outputFormat)
                                    if (audioTrackIdx >= 0 && audioFormat != null) {
                                        muxerAudioTrack = activeMuxer.addTrack(audioFormat)
                                    }
                                    activeMuxer.start()
                                    muxerStarted = true
                                }
                                outIdx >= 0 -> {
                                    lastOutput = System.nanoTime()
                                    try {
                                        if ((encInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0 && encInfo.size > 0) {
                                            check(muxerStarted) { "Chybí formát výstupní stopy." }
                                            val outBuf = checkNotNull(activeEncoder.getOutputBuffer(outIdx))
                                            outBuf.position(encInfo.offset)
                                            outBuf.limit(encInfo.offset + encInfo.size)
                                            activeMuxer.writeSampleData(muxerVideoTrack, outBuf, encInfo)
                                            writtenPackets++
                                            val encoded = checkNotNull(pending.remove(encInfo.presentationTimeUs)) {
                                                "Enkodér změnil čas snímku."
                                            }
                                            encoded.sample.since(Stage.ENCODE, pollStart)
                                            profile.record(encoded.ptsUs, encoded.facesCount, encoded.sample, encoded.backend, encoded.nodes)
                                        }
                                    } finally {
                                        activeEncoder.releaseOutputBuffer(outIdx, false)
                                    }
                                    if ((encInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                                        encodeDone = true
                                        return
                                    }
                                }
                            }
                        }
                    }

                    suspend fun nextEncoderBuffer(sample: FrameSample? = null): Int {
                        val start = System.nanoTime()
                        while (true) {
                            currentCoroutineContext().ensureActive()
                            check(!encodeDone && System.nanoTime() - start < CODEC_TIMEOUT_NS) {
                                "Enkodér nepřijímá další snímky."
                            }
                            val wait = System.nanoTime()
                            val input = activeEncoder.dequeueInputBuffer(10_000L)
                            sample?.since(Stage.ENCODE, wait)
                            if (input >= 0) return input
                            drainEncoder(endOfStream = false)
                        }
                    }

                    for (frame in encodeChannel) {
                        currentCoroutineContext().ensureActive()
                        lastPtsUs = frame.ptsUs
                        facesSwapped += frame.facesCount
                        val encInIdx = nextEncoderBuffer(frame.sample)
                        val encodeStart = System.nanoTime()
                        val encInBuf = activeEncoder.getInputBuffer(encInIdx)!!
                        val bytesWritten = YuvUtils.bitmapToYuvBuffer(
                            frame.bitmap,
                            encInBuf,
                            semiPlanar,
                            encScratch,
                            rowStride = encStride,
                            sliceHeight = encSliceHeight,
                        )
                        activeEncoder.queueInputBuffer(encInIdx, 0, bytesWritten, frame.ptsUs, 0)
                        frame.sample.since(Stage.ENCODE, encodeStart)
                        check(pending.put(frame.ptsUs, frame) == null) { "Duplicitní čas snímku." }
                        processedFrames++

                        val now = System.nanoTime()
                        if (now - lastEmitNs >= 250_000_000L || processedFrames == 1) {
                            lastEmitNs = now
                            val elapsed = ((now - startNs) / 1e9).toFloat().coerceAtLeast(0.01f)
                            val fpsSpeed = processedFrames / elapsed
                            val pct = if (estTotalFrames > 0) {
                                min(0.99f, processedFrames.toFloat() / estTotalFrames)
                            } else 0f
                            val eta = if (estTotalFrames > 0 && fpsSpeed > 0.05f) {
                                max(0f, (estTotalFrames - processedFrames) / fpsSpeed)
                            } else 0f
                            val preview = if (now - lastPreviewNs >= 900_000_000L || processedFrames == 1) {
                                lastPreviewNs = now
                                scalePreview(frame.bitmap, 420)
                            } else null

                            onProgress(
                                VideoProgress(
                                    progress = pct,
                                    processedFrames = processedFrames,
                                    totalFrames = estTotalFrames,
                                    facesSwapped = facesSwapped,
                                    fpsSpeed = fpsSpeed,
                                    etaSeconds = eta,
                                    previewFrame = preview,
                                    encoderName = encName,
                                    decoderName = decName,
                                    aiBackend = engine.activeBackendReport,
                                    timings = profile.summary(false) + "\n" + frame.nodes,
                                )
                            )
                        }

                        // Return reusable Bitmap to Stage 1
                        freePool.send(frame.bitmap)
                        drainEncoder(endOfStream = false)
                    }

                    // Signal EOS to encoder and flush remaining packets
                    check(processedFrames > 0) { "Dekodér nevrátil žádné snímky." }
                    val eosIdx = nextEncoderBuffer()
                    activeEncoder.queueInputBuffer(
                        eosIdx, 0, 0, lastPtsUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM
                    )
                    drainEncoder(endOfStream = true)
                    check(pending.isEmpty() && writtenPackets == processedFrames) { "Enkodér vynechal snímky." }
                }

                decodeJob.join()
                aiJob.join()
                encodeJob.join()
            }

            check(muxerStarted && writtenPackets > 0) { "Enkodér nevytvořil video." }
            val audioStart = System.nanoTime()
            // Copy original audio track directly without re-encoding
            if (muxerStarted && audioTrackIdx >= 0 && muxerAudioTrack >= 0) {
                val audioExtractor = MediaExtractor()
                try {
                    audioExtractor.setDataSource(context, inputUri, null)
                    audioExtractor.selectTrack(audioTrackIdx)
                    val maxBuf = audioFormat?.let { format ->
                        if (format.containsKey(MediaFormat.KEY_MAX_INPUT_SIZE)) format.getInteger(MediaFormat.KEY_MAX_INPUT_SIZE) else 0
                    } ?: 0
                    val audioBuf = ByteBuffer.allocateDirect(maxBuf.coerceIn(256 * 1024, 8 * 1024 * 1024))
                    val info = MediaCodec.BufferInfo()
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        audioBuf.clear()
                        val size = audioExtractor.readSampleData(audioBuf, 0)
                        if (size < 0) break
                        if (durationUs > 0 && audioExtractor.sampleTime > durationUs) break
                        info.offset = 0
                        info.size = size
                        info.presentationTimeUs = audioExtractor.sampleTime
                        val flags = audioExtractor.sampleFlags
                        check(flags and MediaExtractor.SAMPLE_FLAG_ENCRYPTED == 0) { "Zvuková stopa je šifrovaná." }
                        info.flags = if (flags and MediaExtractor.SAMPLE_FLAG_SYNC != 0) MediaCodec.BUFFER_FLAG_KEY_FRAME else 0
                        muxer.writeSampleData(muxerAudioTrack, audioBuf, info)
                        audioExtractor.advance()
                    }
                } finally {
                    runCatching { audioExtractor.release() }
                }
            }

            currentCoroutineContext().ensureActive()
            // Propagate MP4 finalization errors before reporting success.
            val muxStart = System.nanoTime()
            activeMuxer.stop()
            val finishNs = System.nanoTime()
            check(outputFile.length() > 0) { "Výstupní soubor je prázdný." }
            val totalElapsed = ((System.nanoTime() - startNs) / 1e9).toFloat().coerceAtLeast(0.01f)
            val timings = profile.summary(true) +
                "\nZvuk ${(muxStart - audioStart) / 1_000_000} ms • Uzavření MP4 ${(finishNs - muxStart) / 1_000_000} ms" +
                "\n${engine.swapNodes}\n$runtime"
            android.util.Log.i("KirkifyVideo", timings)
            writer.close()
            val finalProg = VideoProgress(
                progress = 1f,
                processedFrames = processedFrames,
                totalFrames = processedFrames,
                facesSwapped = facesSwapped,
                fpsSpeed = processedFrames / totalElapsed,
                etaSeconds = 0f,
                encoderName = encName,
                decoderName = decName,
                aiBackend = engine.activeBackendReport,
                timings = timings,
            )
            completed = true
            onProgress(finalProg)
            finalProg
        } catch (ce: CancellationException) {
            outputFile.delete()
            throw ce
        } catch (t: Throwable) {
            outputFile.delete()
            throw t
        } finally {
            runCatching { writer?.close() }
            if (!completed) csv.delete()
            runCatching { decoder?.stop() }
            runCatching { decoder?.release() }
            runCatching { encoder?.stop() }
            runCatching { encoder?.release() }
            runCatching { muxer?.release() }
            runCatching { extractor.release() }
        }
    }

    @Suppress("DEPRECATION")
    private fun pickEncoderColorFormat(caps: MediaCodecInfo.CodecCapabilities): Pair<Int, Boolean> {
        val fmts = caps.colorFormats.toSet()
        return when {
            MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar in fmts ->
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar to true
            MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar in fmts ->
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar to false
            else ->
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible to true
        }
    }

    private fun scalePreview(bmp: Bitmap, maxWidth: Int): Bitmap {
        if (bmp.width <= maxWidth) return bmp.copy(Bitmap.Config.ARGB_8888, false)
        val scale = maxWidth.toFloat() / bmp.width
        return bmp.scale(maxWidth, (bmp.height * scale).toInt().coerceAtLeast(1))
    }
}
