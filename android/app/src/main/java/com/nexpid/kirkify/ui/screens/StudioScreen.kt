package com.nexpid.kirkify.ui.screens

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AddPhotoAlternate
import androidx.compose.material.icons.rounded.ArrowBack
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ExpandLess
import androidx.compose.material.icons.rounded.ExpandMore
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.nexpid.kirkify.data.ModelSpec
import com.nexpid.kirkify.data.SourceFaceItem
import com.nexpid.kirkify.data.SourceMode
import com.nexpid.kirkify.engine.QualityPreset
import com.nexpid.kirkify.service.VideoJobStatus
import com.nexpid.kirkify.ui.MainViewModel
import com.nexpid.kirkify.ui.components.FaceOverlayImage
import com.nexpid.kirkify.ui.theme.KirkifySuccess
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.roundToInt

@Composable
fun StudioScreen(
    viewModel: MainViewModel,
    onNavigateToModels: () -> Unit,
    onNavigateToFaces: () -> Unit,
) {
    val st by viewModel.studio.collectAsState()
    val settings by viewModel.settings.collectAsState()
    val modelStates by viewModel.modelStates.collectAsState()
    val videoJob by viewModel.videoJobState.collectAsState()
    val customs by viewModel.customSources.collectAsState()
    val builtins by viewModel.builtinSources.collectAsState()

    val requiredReady = remember(modelStates) {
        modelStates.filter { it.spec.required }.all { it.status.name == "INSTALLED" }
    }
    val enhancerReady = remember(modelStates) {
        modelStates.firstOrNull { it.spec == ModelSpec.GFPGAN_1_4_FP16 }?.status?.name == "INSTALLED"
    }

    var advancedOpen by remember { mutableStateOf(false) }

    val mediaPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia(),
    ) { uri ->
        if (uri != null) viewModel.loadTargetMedia(uri)
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        // Missing models banner
        if (!requiredReady) {
            Surface(
                shape = RoundedCornerShape(22.dp),
                color = MaterialTheme.colorScheme.secondaryContainer,
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(14.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Icon(Icons.Rounded.Warning, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                    Column(Modifier.weight(1f)) {
                        Text("Chybí AI modely", style = MaterialTheme.typography.titleSmall)
                        Text(
                            "Stáhni mobilní modely (~280 MB) v HW & Modely.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Button(
                        onClick = onNavigateToModels,
                        shape = CircleShape,
                        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp),
                    ) {
                        Text("Stáhnout")
                    }
                }
            }
        }

        // Media Stage Card
        Card(
            shape = RoundedCornerShape(26.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(Modifier.weight(1f)) {
                        Text("Cílové médium", style = MaterialTheme.typography.titleMedium)
                        Text(
                            if (st.mediaUri == null) "Vyber fotku nebo video z galerie"
                            else "${st.mediaName}${st.videoInfo?.let { " • ${it.width}×${it.height}" } ?: ""}",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                    if (st.mediaUri != null) {
                        IconButton(onClick = { viewModel.clearTargetMedia() }) {
                            Icon(Icons.Rounded.Close, contentDescription = "Zavřít")
                        }
                    }
                    FilledTonalButton(
                        onClick = {
                            mediaPicker.launch(
                                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageAndVideo)
                            )
                        },
                        shape = CircleShape,
                        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp),
                    ) {
                        Icon(Icons.Rounded.AddPhotoAlternate, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text(if (st.mediaUri == null) "Vybrat" else "Změnit")
                    }
                }

                if (st.baseBitmap == null) {
                    // Bubbly empty drop area
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(210.dp)
                            .clip(RoundedCornerShape(22.dp))
                            .background(MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.6f))
                            .border(1.5.dp, MaterialTheme.colorScheme.outline, RoundedCornerShape(22.dp))
                            .clickable {
                                mediaPicker.launch(
                                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageAndVideo)
                                )
                            },
                        contentAlignment = Alignment.Center,
                    ) {
                        Column(horizontalAlignment = Alignment.CenterHorizontally) {
                            Surface(
                                shape = RoundedCornerShape(20.dp),
                                color = MaterialTheme.colorScheme.primaryContainer,
                                modifier = Modifier.size(60.dp),
                            ) {
                                Box(contentAlignment = Alignment.Center) {
                                    Icon(
                                        Icons.Rounded.AddPhotoAlternate,
                                        contentDescription = null,
                                        tint = MaterialTheme.colorScheme.onPrimaryContainer,
                                        modifier = Modifier.size(30.dp),
                                    )
                                }
                            }
                            Spacer(Modifier.height(12.dp))
                            Text("Klepni pro výběr fotky / videa", style = MaterialTheme.typography.titleSmall)
                            Text(
                                "Zpracování běží 100% lokálně v telefonu",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                } else {
                    // Toolbar: Znovu / Preview (no Przed/Po slider!)
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        if (st.showingPreview) {
                            TextButton(
                                onClick = { viewModel.backToDetectionView() },
                                contentPadding = PaddingValues(horizontal = 8.dp),
                            ) {
                                Icon(Icons.Rounded.ArrowBack, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(4.dp))
                                Text("Detekce")
                            }
                        } else {
                            Spacer(Modifier.width(1.dp))
                        }

                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedButton(
                                onClick = { viewModel.detectTargetFaces() },
                                enabled = !st.isDetecting && requiredReady,
                                shape = CircleShape,
                                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp),
                            ) {
                                Icon(Icons.Rounded.Refresh, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(4.dp))
                                Text("Znovu")
                            }
                            FilledTonalButton(
                                onClick = { viewModel.runPreviewSwap() },
                                enabled = !st.isGeneratingPreview && requiredReady,
                                shape = CircleShape,
                                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 6.dp),
                            ) {
                                if (st.isGeneratingPreview) {
                                    CircularProgressIndicator(modifier = Modifier.size(15.dp), strokeWidth = 2.dp)
                                } else {
                                    Text("Preview")
                                }
                            }
                        }
                    }

                    // Video Scrubber
                    if (st.isVideo && st.videoInfo != null && st.videoInfo!!.durationMs > 0) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(16.dp))
                                .background(MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.55f))
                                .padding(horizontal = 12.dp, vertical = 8.dp),
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                            ) {
                                Text(
                                    "Čas snímku: ${"%.2f".format(st.videoScrubMs / 1000f)} s",
                                    style = MaterialTheme.typography.labelMedium,
                                )
                                Text(
                                    "${"%.1f".format(st.videoInfo!!.durationMs / 1000f)} s",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                            Slider(
                                value = st.videoScrubMs.toFloat(),
                                onValueChange = { viewModel.setVideoScrubMs(it.toLong()) },
                                onValueChangeFinished = { viewModel.detectTargetFaces() },
                                valueRange = 0f..st.videoInfo!!.durationMs.toFloat().coerceAtLeast(100f),
                            )
                        }
                    }

                    // Main Canvas: either translucent face detection OR swapped preview
                    Box(contentAlignment = Alignment.Center) {
                        if (st.showingPreview && st.previewBitmap != null) {
                            val bmp = st.previewBitmap!!
                            val ratio = (bmp.width.toFloat() / bmp.height.coerceAtLeast(1)).coerceIn(0.45f, 2.2f)
                            Image(
                                bitmap = bmp.asImageBitmap(),
                                contentDescription = "Preview",
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .heightIn(max = 380.dp)
                                    .aspectRatio(ratio)
                                    .clip(RoundedCornerShape(20.dp)),
                                contentScale = ContentScale.Fit,
                            )
                        } else {
                            FaceOverlayImage(
                                bitmap = st.baseBitmap!!,
                                faces = st.detectedFaces,
                                isFaceActive = { idx -> st.swapAllFaces || idx in st.selectedTargetFaces },
                                onFaceClick = { viewModel.toggleTargetFace(it) },
                            )
                        }

                        if (st.isDetecting) {
                            Box(
                                modifier = Modifier
                                    .matchParentSize()
                                    .clip(RoundedCornerShape(20.dp))
                                    .background(Color.Black.copy(alpha = 0.45f)),
                                contentAlignment = Alignment.Center,
                            ) {
                                CircularProgressIndicator(color = Color.White)
                            }
                        }
                    }

                    if (st.showingPreview && st.previewMeta.isNotBlank()) {
                        Text(
                            st.previewMeta,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }

                    // Detected face chips + swap-all switch
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            "Obličeje (${st.detectedFaces.size})",
                            style = MaterialTheme.typography.titleSmall,
                        )
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text("Všechny", style = MaterialTheme.typography.bodySmall)
                            Spacer(Modifier.width(8.dp))
                            Switch(
                                checked = st.swapAllFaces,
                                onCheckedChange = { viewModel.toggleSwapAll(it) },
                            )
                        }
                    }

                    if (st.detectedFaces.isNotEmpty()) {
                        LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            items(st.detectedFaces, key = { it.index }) { face ->
                                val active = st.swapAllFaces || face.index in st.selectedTargetFaces
                                Surface(
                                    onClick = { viewModel.toggleTargetFace(face.index) },
                                    shape = CircleShape,
                                    color = if (active) KirkifySuccess.copy(alpha = 0.16f)
                                    else MaterialTheme.colorScheme.surfaceVariant,
                                    border = BorderStroke(
                                        1.5.dp,
                                        if (active) KirkifySuccess else MaterialTheme.colorScheme.outline,
                                    ),
                                ) {
                                    Row(
                                        modifier = Modifier.padding(start = 5.dp, end = 12.dp, top = 5.dp, bottom = 5.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    ) {
                                        face.thumbnail?.let { thumb ->
                                            Image(
                                                bitmap = thumb.asImageBitmap(),
                                                contentDescription = null,
                                                modifier = Modifier
                                                    .size(34.dp)
                                                    .clip(CircleShape),
                                                contentScale = ContentScale.Crop,
                                            )
                                        }
                                        Column {
                                            Text("#${face.index}", style = MaterialTheme.typography.labelMedium)
                                            Text(
                                                "${(face.score * 100).toInt()}%",
                                                style = MaterialTheme.typography.bodySmall,
                                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Source Face Selection Card
        Card(
            shape = RoundedCornerShape(26.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text("Zdrojový obličej", style = MaterialTheme.typography.titleMedium)
                    TextButton(onClick = onNavigateToFaces) { Text("Knihovna →") }
                }

                // Clean bubbly segmented mode pills (no nested border bug!)
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    SourceMode.entries.forEach { mode ->
                        val active = st.sourceMode == mode
                        val label = if (mode == SourceMode.SELECTED) {
                            "${mode.label} (${st.selectedSources.size})"
                        } else mode.label
                        Surface(
                            onClick = { viewModel.setSourceMode(mode) },
                            shape = CircleShape,
                            color = if (active) MaterialTheme.colorScheme.primaryContainer
                            else MaterialTheme.colorScheme.surfaceVariant,
                            modifier = Modifier.weight(1f),
                        ) {
                            Box(
                                modifier = Modifier.padding(vertical = 10.dp, horizontal = 6.dp),
                                contentAlignment = Alignment.Center,
                            ) {
                                Text(
                                    label,
                                    style = MaterialTheme.typography.labelMedium,
                                    color = if (active) MaterialTheme.colorScheme.onPrimaryContainer
                                    else MaterialTheme.colorScheme.onSurfaceVariant,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                    }
                }

                val quickItems = remember(customs, builtins) { customs + builtins }
                LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    items(quickItems, key = { it.id }) { item ->
                        val active = st.selectedSources.any { it.sourceId == item.id }
                        QuickSourceTile(
                            item = item,
                            active = active,
                            onClick = { viewModel.toggleSourceSelection(item.id, 0) },
                        )
                    }
                }
            }
        }

        // Quality Presets + Collapsible Advanced + Main CTA
        Card(
            shape = RoundedCornerShape(26.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Text("Kvalita & Render", style = MaterialTheme.typography.titleMedium)

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    QualityPreset.entries.forEach { preset ->
                        val active = settings.qualityPreset == preset
                        Surface(
                            onClick = { viewModel.applyQualityPreset(preset) },
                            shape = RoundedCornerShape(18.dp),
                            color = if (active) MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.85f)
                            else MaterialTheme.colorScheme.surfaceVariant,
                            border = BorderStroke(
                                1.5.dp,
                                if (active) MaterialTheme.colorScheme.primary else Color.Transparent,
                            ),
                            modifier = Modifier.weight(1f),
                        ) {
                            Column(
                                modifier = Modifier.padding(vertical = 11.dp, horizontal = 6.dp),
                                horizontalAlignment = Alignment.CenterHorizontally,
                            ) {
                                Text(preset.label, style = MaterialTheme.typography.labelLarge)
                                Text(
                                    preset.subtitle,
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                    }
                }

                if (settings.useEnhancer && !enhancerReady) {
                    Text(
                        "GFPGAN 1.4 FP16 není stažen — stáhni ho v HW & Modely pro plné HD.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.primary,
                    )
                }

                // Collapsible Advanced Settings
                Surface(
                    shape = RoundedCornerShape(18.dp),
                    color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f),
                ) {
                    Column(Modifier.fillMaxWidth()) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable { advancedOpen = !advancedOpen }
                                .padding(horizontal = 14.dp, vertical = 12.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text("Pokročilé nastavení", style = MaterialTheme.typography.titleSmall)
                            Icon(
                                if (advancedOpen) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore,
                                contentDescription = null,
                            )
                        }
                        AnimatedVisibility(visible = advancedOpen) {
                            Column(
                                modifier = Modifier.padding(start = 14.dp, end = 14.dp, bottom = 14.dp),
                                verticalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                Row(
                                    Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Text("HD Enhancer (GFPGAN)", style = MaterialTheme.typography.bodyMedium)
                                    Switch(
                                        checked = settings.useEnhancer,
                                        onCheckedChange = { on -> viewModel.updateAdvanced { it.copy(useEnhancer = on) } },
                                    )
                                }
                                Text("Síla HD vylepšení: ${(settings.enhancerBlend * 100).roundToInt()}%", style = MaterialTheme.typography.bodySmall)
                                Slider(
                                    value = settings.enhancerBlend,
                                    onValueChange = { v -> viewModel.updateAdvanced { it.copy(enhancerBlend = v) } },
                                    valueRange = 0f..1f,
                                )
                                Text("Zjemnění okrajů masky: ${(settings.maskFeather * 100).roundToInt()}%", style = MaterialTheme.typography.bodySmall)
                                Slider(
                                    value = settings.maskFeather,
                                    onValueChange = { v -> viewModel.updateAdvanced { it.copy(maskFeather = v) } },
                                    valueRange = 0.03f..0.38f,
                                )
                                Row(
                                    Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Text("Barevné sladění pleti", style = MaterialTheme.typography.bodyMedium)
                                    Switch(
                                        checked = settings.colorMatch,
                                        onCheckedChange = { on -> viewModel.updateAdvanced { it.copy(colorMatch = on) } },
                                    )
                                }
                                Text("Práh detekce: ${"%.2f".format(settings.detThresh)}", style = MaterialTheme.typography.bodySmall)
                                Slider(
                                    value = settings.detThresh,
                                    onValueChange = { v -> viewModel.updateAdvanced { it.copy(detThresh = v) } },
                                    valueRange = 0.2f..0.9f,
                                )
                                if (st.isVideo) {
                                    Text("Frame step: ${settings.frameStep} (každý ${settings.frameStep}. snímek)", style = MaterialTheme.typography.bodySmall)
                                    Slider(
                                        value = settings.frameStep.toFloat(),
                                        onValueChange = { v -> viewModel.updateAdvanced { it.copy(frameStep = v.roundToInt().coerceAtLeast(1)) } },
                                        valueRange = 1f..6f,
                                        steps = 4,
                                    )
                                    Text("Bitrate videa: ${settings.videoBitrateMbps} Mbps", style = MaterialTheme.typography.bodySmall)
                                    Slider(
                                        value = settings.videoBitrateMbps.toFloat(),
                                        onValueChange = { v -> viewModel.updateAdvanced { it.copy(videoBitrateMbps = v.roundToInt()) } },
                                        valueRange = 4f..24f,
                                    )
                                }
                            }
                        }
                    }
                }

                Button(
                    onClick = { viewModel.startKirkify() },
                    enabled = st.mediaUri != null && requiredReady && !st.isRenderingImage && videoJob.status != VideoJobStatus.RUNNING,
                    shape = CircleShape,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(54.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.primaryContainer),
                ) {
                    if (st.isRenderingImage) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(20.dp),
                            strokeWidth = 2.5.dp,
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                        )
                        Spacer(Modifier.width(10.dp))
                        Text("Zpracovávám…", color = MaterialTheme.colorScheme.onPrimaryContainer)
                    } else {
                        Icon(
                            Icons.Rounded.AutoAwesome,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.onPrimaryContainer,
                        )
                        Spacer(Modifier.width(8.dp))
                        Text(
                            "Spustit Kirkify",
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                        )
                    }
                }
            }
        }

        // Image Result Card
        st.outputImageBitmap?.let { outBmp ->
            Card(
                shape = RoundedCornerShape(26.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                border = BorderStroke(1.dp, KirkifySuccess.copy(alpha = 0.5f)),
            ) {
                Column(
                    Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Text("Výsledek (uloženo do Galerie)", style = MaterialTheme.typography.titleMedium)
                    val ratio = (outBmp.width.toFloat() / outBmp.height.coerceAtLeast(1)).coerceIn(0.45f, 2.2f)
                    Image(
                        bitmap = outBmp.asImageBitmap(),
                        contentDescription = "Hotový obrázek",
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(max = 380.dp)
                            .aspectRatio(ratio)
                            .clip(RoundedCornerShape(18.dp)),
                        contentScale = ContentScale.Fit,
                    )
                    st.outputImageFile?.let { file ->
                        Button(
                            onClick = { viewModel.shareOutput(file, "image/png") },
                            shape = CircleShape,
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Icon(Icons.Rounded.Share, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp))
                            Text("Sdílet obrázek")
                        }
                    }
                }
            }
        }

        // Active / Finished Video Job Card (keeps last preview frame visible without layout jump!)
        if (videoJob.status != VideoJobStatus.IDLE) {
            Card(
                shape = RoundedCornerShape(26.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
            ) {
                Column(
                    Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Row(
                        Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            when (videoJob.status) {
                                VideoJobStatus.RUNNING -> "Renderuji video (${(videoJob.progress * 100).toInt()}%)"
                                VideoJobStatus.COMPLETED -> "Video hotovo (uloženo do Movies/Kirkify)"
                                VideoJobStatus.CANCELLED -> "Zrušeno"
                                VideoJobStatus.FAILED -> "Render selhal"
                                VideoJobStatus.IDLE -> ""
                            },
                            style = MaterialTheme.typography.titleMedium,
                        )
                        if (videoJob.status == VideoJobStatus.RUNNING) {
                            OutlinedButton(
                                onClick = { viewModel.cancelVideoRender() },
                                shape = CircleShape,
                                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp),
                            ) { Text("Zrušit") }
                        }
                    }
                    LinearProgressIndicator(
                        progress = { videoJob.progress },
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(10.dp)
                            .clip(CircleShape),
                    )
                    Text(
                        buildString {
                            append("Snímky: ${videoJob.processedFrames}/${videoJob.totalFrames.takeIf { it > 0 } ?: "?"}")
                            if (videoJob.fpsSpeed > 0f) append(" • ${"%.1f".format(videoJob.fpsSpeed)} FPS")
                            if (videoJob.status == VideoJobStatus.RUNNING && videoJob.etaSeconds > 0f) {
                                append(" • ETA ${videoJob.etaSeconds.toInt()}s")
                            }
                            if (videoJob.encoderName.isNotBlank()) append(" • ${videoJob.encoderName}")
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )

                    // Fixed-height preview frame area prevents layout jumping between updates
                    if (videoJob.status == VideoJobStatus.RUNNING) {
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(220.dp)
                                .clip(RoundedCornerShape(18.dp))
                                .background(MaterialTheme.colorScheme.surfaceVariant),
                            contentAlignment = Alignment.Center,
                        ) {
                            videoJob.lastPreview?.let { bmp ->
                                Image(
                                    bitmap = bmp.asImageBitmap(),
                                    contentDescription = "Živý náhled",
                                    modifier = Modifier.fillMaxSize(),
                                    contentScale = ContentScale.Fit,
                                )
                            } ?: CircularProgressIndicator()
                        }
                    }

                    videoJob.error?.let {
                        Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
                    }

                    if (videoJob.status == VideoJobStatus.COMPLETED && videoJob.outputFile != null) {
                        Button(
                            onClick = { viewModel.shareOutput(videoJob.outputFile!!, "video/mp4") },
                            shape = CircleShape,
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Icon(Icons.Rounded.Share, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp))
                            Text("Sdílet video")
                        }
                    }
                }
            }
        }

        Spacer(Modifier.height(12.dp))
    }
}

@Composable
private fun QuickSourceTile(
    item: SourceFaceItem,
    active: Boolean,
    onClick: () -> Unit,
) {
    val ctx = LocalContext.current
    val thumb by produceState<Bitmap?>(initialValue = null, key1 = item.id) {
        value = withContext(Dispatchers.IO) {
            runCatching {
                when {
                    item.assetPath != null -> ctx.assets.open(item.assetPath).use { BitmapFactory.decodeStream(it) }
                    item.filePath != null -> BitmapFactory.decodeFile(item.filePath)
                    else -> null
                }?.let { Bitmap.createScaledBitmap(it, 160, 160, true) }
            }.getOrNull()
        }
    }

    Box(
        modifier = Modifier
            .size(72.dp)
            .clip(RoundedCornerShape(18.dp))
            .background(MaterialTheme.colorScheme.surfaceVariant)
            .border(
                width = if (active) 2.5.dp else 1.dp,
                color = if (active) KirkifySuccess else MaterialTheme.colorScheme.outlineVariant,
                shape = RoundedCornerShape(18.dp),
            )
            .clickable(onClick = onClick),
    ) {
        thumb?.let {
            Image(
                bitmap = it.asImageBitmap(),
                contentDescription = item.name,
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize(),
            )
        }
        Box(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .background(Color.Black.copy(alpha = 0.55f))
                .padding(vertical = 2.dp, horizontal = 4.dp),
        ) {
            Text(
                item.name,
                style = MaterialTheme.typography.bodySmall,
                color = Color.White,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}
