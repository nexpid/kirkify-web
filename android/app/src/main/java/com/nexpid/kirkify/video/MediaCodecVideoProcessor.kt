package com.nexpid.kirkify.video

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import com.nexpid.kirkify.engine.AiBackend
import com.nexpid.kirkify.engine.OnnxFaceEngine
import com.nexpid.kirkify.engine.SwapOptions
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import kotlin.math.max
import kotlin.math.min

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
)

/**
 * Hardware-accelerated Android video pipeline using:
 *   MediaExtractor -> HW MediaCodec Decoder -> OnnxFaceEngine -> HW MediaCodec H.264 Encoder -> MediaMuxer
 * Preserves original audio track without re-encoding and uses zero temp PNG files on disk.
 */
object MediaCodecVideoProcessor {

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
                videoFormat.getInteger(MediaFormat.KEY_ROTATION)
            } else 0
            val durationUs = if (videoFormat.containsKey(MediaFormat.KEY_DURATION)) {
                videoFormat.getLong(MediaFormat.KEY_DURATION)
            } else 0L
            val fps = if (videoFormat.containsKey(MediaFormat.KEY_FRAME_RATE)) {
                videoFormat.getInteger(MediaFormat.KEY_FRAME_RATE).toFloat().coerceIn(1f, 120f)
            } else 30f

            val (rotW, rotH) = if (rotation == 90 || rotation == 270) rawH to rawW else rawW to rawH
            val outW = rotW - (rotW % 2)
            val outH = rotH - (rotH % 2)
            val step = options.frameStep.coerceAtLeast(1)
            val estTotalFrames = if (durationUs > 0) {
                max(1, ((durationUs / 1_000_000.0 * fps) / step).toInt())
            } else 0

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

            // Configure HW Encoder (H.264)
            encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            val encCaps = encoder.codecInfo.getCapabilitiesForType(MediaFormat.MIMETYPE_VIDEO_AVC)
            val (colorFormat, semiPlanar) = pickEncoderColorFormat(encCaps)
            val encFormat = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, outW, outH).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, colorFormat)
                setInteger(MediaFormat.KEY_BIT_RATE, options.videoBitrateMbps.coerceIn(2, 30) * 1_000_000)
                setInteger(MediaFormat.KEY_FRAME_RATE, max(1, (fps / step).toInt()))
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2)
            }
            encoder.configure(encFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            encoder.start()
            val encName = encoder.name

            outputFile.parentFile?.mkdirs()
            if (outputFile.exists()) outputFile.delete()
            muxer = MediaMuxer(outputFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            var muxerVideoTrack = -1
            var muxerAudioTrack = -1
            var muxerStarted = false

            val decInfo = MediaCodec.BufferInfo()
            val encInfo = MediaCodec.BufferInfo()
            var inputDone = false
            var decodeDone = false
            var encodeDone = false

            var rawFrameIdx = 0
            var processedFrames = 0
            var facesSwapped = 0
            val startNs = System.nanoTime()
            var lastEmitNs = 0L
            var lastPreviewNs = 0L

            fun drainEncoder(endOfStream: Boolean) {
                while (true) {
                    val outIdx = encoder.dequeueOutputBuffer(encInfo, if (endOfStream) 10_000L else 0L)
                    when {
                        outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                            if (!endOfStream) return
                        }
                        outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            check(!muxerStarted) { "Muxer již běží." }
                            muxerVideoTrack = muxer.addTrack(encoder.outputFormat)
                            if (audioTrackIdx >= 0 && audioFormat != null) {
                                muxerAudioTrack = muxer.addTrack(audioFormat)
                            }
                            muxer.start()
                            muxerStarted = true
                        }
                        outIdx >= 0 -> {
                            val outBuf = encoder.getOutputBuffer(outIdx)
                            if (outBuf != null && (encInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                                if (muxerStarted && encInfo.size > 0) {
                                    outBuf.position(encInfo.offset)
                                    outBuf.limit(encInfo.offset + encInfo.size)
                                    muxer.writeSampleData(muxerVideoTrack, outBuf, encInfo)
                                }
                            }
                            encoder.releaseOutputBuffer(outIdx, false)
                            if ((encInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                                encodeDone = true
                                return
                            }
                        }
                    }
                }
            }

            while (!encodeDone) {
                currentCoroutineContext().ensureActive()

                if (!inputDone) {
                    val inIdx = decoder.dequeueInputBuffer(10_000L)
                    if (inIdx >= 0) {
                        val inBuf = decoder.getInputBuffer(inIdx)!!
                        val sampleSize = extractor.readSampleData(inBuf, 0)
                        if (sampleSize < 0) {
                            decoder.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            decoder.queueInputBuffer(inIdx, 0, sampleSize, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }

                if (!decodeDone) {
                    val outIdx = decoder.dequeueOutputBuffer(decInfo, 10_000L)
                    if (outIdx >= 0) {
                        val isEos = (decInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                        if (decInfo.size > 0) {
                            val shouldProcess = (rawFrameIdx % step) == 0
                            rawFrameIdx++
                            if (shouldProcess) {
                                val image = decoder.getOutputImage(outIdx)
                                if (image != null) {
                                    val frameBmp = try {
                                        YuvUtils.imageToBitmap(image, rotation)
                                    } finally {
                                        image.close()
                                    }
                                    val evenBmp = if (frameBmp.width != outW || frameBmp.height != outH) {
                                        Bitmap.createScaledBitmap(frameBmp, outW, outH, true)
                                    } else frameBmp

                                    val (swapped, count) = engine.swapFaces(
                                        bitmap = evenBmp,
                                        sourceEmbedding = sourceEmbedding,
                                        options = options,
                                        backend = backend,
                                    )
                                    facesSwapped += count

                                    // Feed swapped frame into HW encoder
                                    val encInIdx = encoder.dequeueInputBuffer(20_000L)
                                    if (encInIdx >= 0) {
                                        val encInBuf = encoder.getInputBuffer(encInIdx)!!
                                        val bytesWritten = YuvUtils.bitmapToYuvBuffer(swapped, encInBuf, semiPlanar)
                                        encoder.queueInputBuffer(encInIdx, 0, bytesWritten, decInfo.presentationTimeUs, 0)
                                    }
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
                                            scalePreview(swapped, 420)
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
                                            )
                                        )
                                    }
                                }
                            }
                        }
                        decoder.releaseOutputBuffer(outIdx, false)
                        if (isEos) {
                            decodeDone = true
                            val encInIdx = encoder.dequeueInputBuffer(20_000L)
                            if (encInIdx >= 0) {
                                encoder.queueInputBuffer(encInIdx, 0, 0, decInfo.presentationTimeUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            }
                        }
                    }
                }

                drainEncoder(endOfStream = decodeDone)
            }

            // Copy original audio track directly without re-encoding
            if (muxerStarted && audioTrackIdx >= 0 && muxerAudioTrack >= 0) {
                val audioExtractor = MediaExtractor()
                try {
                    audioExtractor.setDataSource(context, inputUri, null)
                    audioExtractor.selectTrack(audioTrackIdx)
                    val maxBuf = 256 * 1024
                    val audioBuf = ByteBuffer.allocate(maxBuf)
                    val info = MediaCodec.BufferInfo()
                    while (true) {
                        val size = audioExtractor.readSampleData(audioBuf, 0)
                        if (size < 0) break
                        if (durationUs > 0 && audioExtractor.sampleTime > durationUs) break
                        info.offset = 0
                        info.size = size
                        info.presentationTimeUs = audioExtractor.sampleTime
                        info.flags = audioExtractor.sampleFlags
                        muxer.writeSampleData(muxerAudioTrack, audioBuf, info)
                        audioExtractor.advance()
                    }
                } finally {
                    runCatching { audioExtractor.release() }
                }
            }

            val totalElapsed = ((System.nanoTime() - startNs) / 1e9).toFloat().coerceAtLeast(0.01f)
            val finalProg = VideoProgress(
                progress = 1f,
                processedFrames = processedFrames,
                totalFrames = max(processedFrames, estTotalFrames),
                facesSwapped = facesSwapped,
                fpsSpeed = processedFrames / totalElapsed,
                etaSeconds = 0f,
                encoderName = encName,
                decoderName = decName,
            )
            onProgress(finalProg)
            finalProg
        } catch (ce: CancellationException) {
            outputFile.delete()
            throw ce
        } catch (t: Throwable) {
            outputFile.delete()
            throw t
        } finally {
            runCatching { decoder?.stop() }
            runCatching { decoder?.release() }
            runCatching { encoder?.stop() }
            runCatching { encoder?.release() }
            runCatching { muxer?.stop() }
            runCatching { muxer?.release() }
            runCatching { extractor.release() }
        }
    }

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
        return Bitmap.createScaledBitmap(bmp, maxWidth, (bmp.height * scale).toInt().coerceAtLeast(1), true)
    }
}
