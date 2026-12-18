package xyz.nexpid.kirkify.ui.components

import android.graphics.Bitmap
import android.graphics.Paint
import android.graphics.Typeface
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import xyz.nexpid.kirkify.engine.DetectedFace
import kotlin.math.min

/**
 * Displays a bitmap fitted strictly inside [maxHeight] x available width (no overflow into
 * surrounding controls) with interactive rounded translucent face rectangles and pill badges.
 */
@Composable
fun FaceOverlayImage(
    bitmap: Bitmap,
    faces: List<DetectedFace>,
    isFaceActive: (Int) -> Boolean,
    onFaceClick: (Int) -> Unit,
    modifier: Modifier = Modifier,
    maxHeight: Dp = 360.dp,
    sourceStyle: Boolean = false,
) {
    val ratio = (bitmap.width.toFloat() / bitmap.height.coerceAtLeast(1).toFloat()).coerceAtLeast(0.1f)
    val primaryColor = MaterialTheme.colorScheme.primary
    val onPrimaryColor = MaterialTheme.colorScheme.onPrimary
    val tertiaryColor = MaterialTheme.colorScheme.tertiary
    val onTertiaryColor = MaterialTheme.colorScheme.onTertiary
    val surfaceVariantColor = MaterialTheme.colorScheme.surfaceContainerHighest

    BoxWithConstraints(
        modifier = modifier
            .fillMaxWidth()
            .heightIn(max = maxHeight),
        contentAlignment = Alignment.Center,
    ) {
        val availW = maxWidth
        val availH = if (maxHeight < this.maxHeight) maxHeight else this.maxHeight
        val fitW: Dp
        val fitH: Dp
        if (availW / availH > ratio) {
            fitH = availH
            fitW = availH * ratio
        } else {
            fitW = availW
            fitH = availW / ratio
        }

        Box(
            modifier = Modifier
                .size(fitW, fitH)
                .clip(RoundedCornerShape(20.dp))
                .background(MaterialTheme.colorScheme.surfaceContainerHigh),
        ) {
            Image(
                bitmap = bitmap.asImageBitmap(),
                contentDescription = "Náhled s detekcí obličejů",
                contentScale = ContentScale.FillBounds,
                modifier = Modifier.fillMaxSize(),
            )

            if (faces.isNotEmpty()) {
                Canvas(
                    modifier = Modifier
                        .fillMaxSize()
                        .pointerInput(faces) {
                            detectTapGestures { offset ->
                                val nx = offset.x / size.width.coerceAtLeast(1)
                                val ny = offset.y / size.height.coerceAtLeast(1)
                                val hit = faces.firstOrNull { f ->
                                    nx in f.bboxNorm[0]..f.bboxNorm[2] &&
                                        ny in f.bboxNorm[1]..f.bboxNorm[3]
                                }
                                if (hit != null) onFaceClick(hit.index)
                            }
                        },
                ) {
                    val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        textSize = 11.5.dp.toPx()
                        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
                    }

                    for (f in faces) {
                        val x = f.bboxNorm[0] * size.width
                        val y = f.bboxNorm[1] * size.height
                        val w = (f.bboxNorm[2] - f.bboxNorm[0]) * size.width
                        val h = (f.bboxNorm[3] - f.bboxNorm[1]) * size.height
                        val radius = min(20.dp.toPx(), min(w, h) * 0.16f)
                        val active = isFaceActive(f.index)

                        val fillColor: Color
                        val strokeColor: Color
                        val badgeBg: Color
                        val badgeFg: Color

                        when {
                            active -> {
                                fillColor = primaryColor.copy(alpha = 0.24f)
                                strokeColor = primaryColor.copy(alpha = 0.90f)
                                badgeBg = primaryColor.copy(alpha = 0.94f)
                                badgeFg = onPrimaryColor
                            }
                            sourceStyle -> {
                                fillColor = tertiaryColor.copy(alpha = 0.20f)
                                strokeColor = tertiaryColor.copy(alpha = 0.85f)
                                badgeBg = tertiaryColor.copy(alpha = 0.94f)
                                badgeFg = onTertiaryColor
                            }
                            else -> {
                                fillColor = surfaceVariantColor.copy(alpha = 0.22f)
                                strokeColor = Color(0xFF94A3B8).copy(alpha = 0.65f)
                                badgeBg = Color(0xFF1E293B).copy(alpha = 0.86f)
                                badgeFg = Color.White
                            }
                        }

                        drawRoundRect(
                            color = fillColor,
                            topLeft = Offset(x, y),
                            size = Size(w, h),
                            cornerRadius = CornerRadius(radius, radius),
                        )
                        drawRoundRect(
                            color = strokeColor,
                            topLeft = Offset(x, y),
                            size = Size(w, h),
                            cornerRadius = CornerRadius(radius, radius),
                            style = Stroke(width = 2.dp.toPx()),
                        )

                        val label = "#${f.index} • ${(f.score * 100).toInt()}%"
                        val textW = textPaint.measureText(label)
                        val padX = 8.dp.toPx()
                        val pillW = textW + padX * 2
                        val pillH = 22.dp.toPx()
                        val px = x.coerceIn(4.dp.toPx(), (size.width - pillW - 4.dp.toPx()).coerceAtLeast(4.dp.toPx()))
                        val py = if (y >= pillH + 6.dp.toPx()) y - pillH - 6.dp.toPx() else y + 6.dp.toPx()

                        drawRoundRect(
                            color = badgeBg,
                            topLeft = Offset(px, py),
                            size = Size(pillW, pillH),
                            cornerRadius = CornerRadius(pillH / 2f, pillH / 2f),
                        )
                        drawIntoCanvas { canvas ->
                            textPaint.color = badgeFg.toArgb()
                            val baseline = py + pillH / 2f - (textPaint.descent() + textPaint.ascent()) / 2f
                            canvas.nativeCanvas.drawText(label, px + padX, baseline, textPaint)
                        }
                    }
                }
            }
        }
    }
}
