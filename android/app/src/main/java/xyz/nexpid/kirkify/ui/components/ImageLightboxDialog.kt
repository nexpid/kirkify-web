package xyz.nexpid.kirkify.ui.components

import android.graphics.Bitmap
import androidx.activity.BackEventCompat
import androidx.activity.compose.PredictiveBackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.Orientation
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.draggable
import androidx.compose.foundation.gestures.rememberDraggableState
import androidx.compose.foundation.gestures.rememberTransformableState
import androidx.compose.foundation.gestures.transformable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ContainedLoadingIndicator
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import xyz.nexpid.kirkify.data.SourceFaceItem
import xyz.nexpid.kirkify.data.decodeSource
import java.io.File
import kotlin.math.abs

sealed interface LightboxRequest {
    data class Source(val item: SourceFaceItem) : LightboxRequest
    data class RenderedImage(
        val bitmap: Bitmap,
        val title: String,
        val subtitle: String? = null,
        val shareFile: File? = null,
    ) : LightboxRequest
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
fun ImageLightboxOverlay(
    request: LightboxRequest?,
    isSourceSelected: (String) -> Boolean,
    onToggleSource: (String) -> Unit,
    onShareFile: (File) -> Unit,
    onDismiss: () -> Unit,
) {
    // Retain last request while exit animation plays out so the image doesn't vanish abruptly.
    var activeRequest by remember { mutableStateOf<LightboxRequest?>(null) }
    if (request != null) {
        activeRequest = request
    }

    val scope = rememberCoroutineScope()
    val density = LocalDensity.current
    val dismissThresholdPx = with(density) { 140.dp.toPx() }
    val backShiftPx = with(density) { 40.dp.toPx() }

    val backProgress = remember { Animatable(0f) }
    var backDirection by remember { mutableFloatStateOf(1f) }
    val dragOffsetY = remember { Animatable(0f) }

    val zoomAnim = remember { Animatable(1f) }
    var offset by remember { mutableStateOf(Offset.Zero) }
    var viewport by remember { mutableStateOf(IntSize.Zero) }
    var showChrome by remember { mutableStateOf(true) }

    LaunchedEffect(request) {
        if (request != null) {
            backProgress.snapTo(0f)
            dragOffsetY.snapTo(0f)
            zoomAnim.snapTo(1f)
            offset = Offset.Zero
            showChrome = true
        }
    }

    PredictiveBackHandler(enabled = request != null) { progressFlow ->
        try {
            progressFlow.collect { event ->
                backDirection = if (event.swipeEdge == BackEventCompat.EDGE_LEFT) 1f else -1f
                backProgress.snapTo(event.progress.coerceIn(0f, 1f))
            }
            onDismiss()
        } catch (_: CancellationException) {
            scope.launch {
                backProgress.animateTo(
                    0f,
                    animationSpec = spring(
                        dampingRatio = Spring.DampingRatioMediumBouncy,
                        stiffness = Spring.StiffnessMedium,
                    ),
                )
            }
        }
    }

    val transformState = rememberTransformableState { zoomChange, panChange, _ ->
        val nextScale = (zoomAnim.value * zoomChange).coerceIn(1f, 5f)
        val maxX = (viewport.width * (nextScale - 1f)) / 2f
        val maxY = (viewport.height * (nextScale - 1f)) / 2f
        scope.launch { zoomAnim.snapTo(nextScale) }
        offset = if (nextScale <= 1.01f) {
            Offset.Zero
        } else {
            Offset(
                x = (offset.x + panChange.x).coerceIn(-maxX, maxX),
                y = (offset.y + panChange.y).coerceIn(-maxY, maxY),
            )
        }
    }

    val verticalDragState = rememberDraggableState { delta ->
        if (zoomAnim.value <= 1.01f) {
            scope.launch {
                dragOffsetY.snapTo(dragOffsetY.value + delta)
            }
        }
    }

    AnimatedVisibility(
        visible = request != null,
        enter = fadeIn(animationSpec = tween(220)) + scaleIn(
            initialScale = 0.90f,
            animationSpec = spring(
                dampingRatio = 0.86f,
                stiffness = Spring.StiffnessMediumLow,
            ),
        ),
        exit = fadeOut(animationSpec = tween(190)) + scaleOut(
            targetScale = 0.88f,
            animationSpec = tween(190),
        ),
        modifier = Modifier.fillMaxSize(),
    ) {
        val current = activeRequest ?: return@AnimatedVisibility
        val ctx = LocalContext.current

        val bitmap: Bitmap?
        val title: String
        val subtitle: String?
        val onShare: (() -> Unit)?
        val actionLabel: String?
        val actionSelected: Boolean
        val onAction: (() -> Unit)?

        when (current) {
            is LightboxRequest.Source -> {
                val thumb by sourceThumbnail(current.item)
                val fullRes by produceState<Bitmap?>(initialValue = null, key1 = current.item.id) {
                    value = withContext(Dispatchers.IO) {
                        runCatching { decodeSource(ctx, current.item, maxDim = 1600) }.getOrNull()
                    }
                }
                val selected = isSourceSelected(current.item.id)
                bitmap = fullRes ?: thumb
                title = current.item.name
                subtitle = when {
                    !current.item.isBuiltin -> "Vlastní obličej"
                    current.item.isHd -> "HD Kirk"
                    else -> "Výchozí Kirk"
                }
                onShare = null
                actionLabel = if (selected) "Vybráno (odebrat)" else "Vybrat obličej"
                actionSelected = selected
                onAction = { onToggleSource(current.item.id) }
            }
            is LightboxRequest.RenderedImage -> {
                bitmap = current.bitmap
                title = current.title
                subtitle = current.subtitle
                onShare = current.shareFile?.let { file -> { onShareFile(file) } }
                actionLabel = null
                actionSelected = false
                onAction = null
            }
        }

        val dragProgress = (abs(dragOffsetY.value) / (dismissThresholdPx * 1.8f)).coerceIn(0f, 1f)
        val dismissProgress = maxOf(backProgress.value, dragProgress)
        val scrimAlpha = (0.94f * (1f - dismissProgress * 0.68f)).coerceIn(0.20f, 0.94f)
        val containerScale = 1f - dismissProgress * 0.18f
        val cornerRadius = (dismissProgress * 28f).dp
        val chromeAlpha = (1f - dismissProgress * 2.4f).coerceIn(0f, 1f)

        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(Color.Black.copy(alpha = scrimAlpha))
                .onSizeChanged { viewport = it }
                .draggable(
                    state = verticalDragState,
                    orientation = Orientation.Vertical,
                    enabled = zoomAnim.value <= 1.01f,
                    onDragStopped = { velocity ->
                        if (abs(dragOffsetY.value) > dismissThresholdPx || abs(velocity) > 1400f) {
                            onDismiss()
                        } else {
                            scope.launch {
                                dragOffsetY.animateTo(
                                    0f,
                                    animationSpec = spring(
                                        dampingRatio = Spring.DampingRatioMediumBouncy,
                                        stiffness = Spring.StiffnessMedium,
                                    ),
                                )
                            }
                        }
                    },
                )
                .pointerInput(current) {
                    detectTapGestures(
                        onTap = {
                            showChrome = !showChrome
                        },
                        onDoubleTap = {
                            val target = if (zoomAnim.value > 1.05f) 1f else 2.5f
                            if (target == 1f) offset = Offset.Zero
                            scope.launch {
                                zoomAnim.animateTo(
                                    target,
                                    animationSpec = spring(
                                        dampingRatio = 0.85f,
                                        stiffness = Spring.StiffnessMediumLow,
                                    ),
                                )
                            }
                        },
                    )
                },
        ) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .graphicsLayer {
                        scaleX = containerScale
                        scaleY = containerScale
                        translationX = backDirection * backProgress.value * backShiftPx
                        translationY = dragOffsetY.value
                        shape = RoundedCornerShape(cornerRadius)
                        clip = dismissProgress > 0.01f
                    },
                contentAlignment = Alignment.Center,
            ) {
                if (bitmap != null) {
                    Image(
                        bitmap = bitmap.asImageBitmap(),
                        contentDescription = title,
                        contentScale = ContentScale.Fit,
                        modifier = Modifier
                            .fillMaxSize()
                            .transformable(
                                state = transformState,
                                canPan = { zoomAnim.value > 1.01f },
                            )
                            .graphicsLayer {
                                val z = zoomAnim.value
                                scaleX = z
                                scaleY = z
                                translationX = offset.x
                                translationY = offset.y
                            },
                    )
                } else {
                    ContainedLoadingIndicator()
                }
            }

            // Floating M3 Expressive top bar
            AnimatedVisibility(
                visible = showChrome && chromeAlpha > 0.05f,
                enter = fadeIn(tween(150)),
                exit = fadeOut(tween(150)),
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .fillMaxWidth()
                    .graphicsLayer { alpha = chromeAlpha },
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .statusBarsPadding()
                        .padding(horizontal = 16.dp, vertical = 12.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Surface(
                        shape = RoundedCornerShape(24.dp),
                        color = MaterialTheme.colorScheme.surfaceContainerHigh.copy(alpha = 0.88f),
                        modifier = Modifier.weight(1f, fill = false),
                    ) {
                        Column(
                            modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp),
                        ) {
                            Text(
                                text = title,
                                style = MaterialTheme.typography.titleSmall,
                                color = MaterialTheme.colorScheme.onSurface,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                            if (!subtitle.isNullOrBlank()) {
                                Text(
                                    text = subtitle,
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                    }

                    Spacer(Modifier.width(10.dp))

                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        if (onShare != null) {
                            FilledTonalIconButton(
                                onClick = onShare,
                                colors = IconButtonDefaults.filledTonalIconButtonColors(
                                    containerColor = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.92f),
                                    contentColor = MaterialTheme.colorScheme.onPrimaryContainer,
                                ),
                            ) {
                                Icon(Icons.Rounded.Share, contentDescription = "Sdílet")
                            }
                        }
                        FilledTonalIconButton(
                            onClick = onDismiss,
                            colors = IconButtonDefaults.filledTonalIconButtonColors(
                                containerColor = MaterialTheme.colorScheme.surfaceContainerHigh.copy(alpha = 0.88f),
                                contentColor = MaterialTheme.colorScheme.onSurface,
                            ),
                        ) {
                            Icon(Icons.Rounded.Close, contentDescription = "Zavřít")
                        }
                    }
                }
            }

            if (actionLabel != null && onAction != null) {
                AnimatedVisibility(
                    visible = showChrome && chromeAlpha > 0.05f,
                    enter = fadeIn(tween(150)),
                    exit = fadeOut(tween(150)),
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .graphicsLayer { alpha = chromeAlpha },
                ) {
                    Button(
                        onClick = onAction,
                        shape = CircleShape,
                        colors = if (actionSelected) {
                            ButtonDefaults.buttonColors(
                                containerColor = MaterialTheme.colorScheme.primaryContainer,
                                contentColor = MaterialTheme.colorScheme.onPrimaryContainer,
                            )
                        } else {
                            ButtonDefaults.buttonColors()
                        },
                        modifier = Modifier
                            .navigationBarsPadding()
                            .padding(bottom = 24.dp),
                    ) {
                        if (actionSelected) {
                            Icon(Icons.Rounded.Check, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(6.dp))
                        }
                        Text(actionLabel)
                    }
                }
            }
        }
    }
}
