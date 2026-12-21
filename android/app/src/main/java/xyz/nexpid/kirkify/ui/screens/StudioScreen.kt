package xyz.nexpid.kirkify.ui.screens

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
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
import androidx.compose.foundation.layout.navigationBarsPadding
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
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.AddPhotoAlternate
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material.icons.rounded.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ButtonGroupDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ContainedLoadingIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearWavyProgressIndicator
import androidx.compose.material3.LoadingIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.ToggleButton
import androidx.compose.material3.ToggleButtonDefaults
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import xyz.nexpid.kirkify.data.ModelSpec
import xyz.nexpid.kirkify.data.SourceFaceItem
import xyz.nexpid.kirkify.data.SourceMode
import xyz.nexpid.kirkify.engine.QualityPreset
import xyz.nexpid.kirkify.service.VideoJobStatus
import xyz.nexpid.kirkify.ui.MainViewModel
import xyz.nexpid.kirkify.ui.components.FaceOverlayImage
import xyz.nexpid.kirkify.ui.components.LightboxRequest
import xyz.nexpid.kirkify.ui.components.sourceThumbnail
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class, ExperimentalMaterial3ExpressiveApi::class)
@Composable
fun StudioScreen(
    viewModel: MainViewModel,
    onNavigateToModels: () -> Unit,
    onNavigateToFaces: () -> Unit,
    onOpenLightbox: (LightboxRequest) -> Unit,
) {
    val ctx = LocalContext.current
    val st by viewModel.studio.collectAsState()
    val preferences by viewModel.settings.collectAsState()
    val settings = preferences.forMedia(st.isVideo)
    val modelStates by viewModel.modelStates.collectAsState()
    val videoJob by viewModel.videoJobState.collectAsState()
    val benchmark by viewModel.benchmark.collectAsState()
    val backendStatus by viewModel.activeBackend.collectAsState()
    val customs by viewModel.customSources.collectAsState()
    val builtins by viewModel.builtinSources.collectAsState()

    val requiredReady = remember(modelStates) {
        modelStates.filter { it.spec.required }.all { it.status.name == "INSTALLED" }
    }
    val enhancerReady = remember(modelStates) {
        modelStates.firstOrNull { it.spec == ModelSpec.GFPGAN_1_4_FP16 }?.status?.name == "INSTALLED"
    }

    var advancedOpen by remember { mutableStateOf(false) }

    val galleryPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        // Even when permission is denied, the cache copy can still be shared.
        viewModel.startKirkify()
    }
    val mediaPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia(),
    ) { uri ->
        if (uri != null) viewModel.loadTargetMedia(uri)
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        // Missing models banner
        if (!requiredReady) {
            Surface(
                shape = MaterialTheme.shapes.large,
                color = MaterialTheme.colorScheme.secondaryContainer,
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Icon(
                        Icons.Rounded.Warning,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onSecondaryContainer,
                    )
                    Column(Modifier.weight(1f)) {
                        Text("Chybí AI modely", style = MaterialTheme.typography.titleSmall)
                        Text(
                            "Stáhni mobilní modely (~545 MB) v záložce Modely.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSecondaryContainer.copy(alpha = 0.8f),
                        )
                    }
                    Button(
                        onClick = onNavigateToModels,
                        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
                    ) {
                        Text("Stáhnout")
                    }
                }
            }
        }

        // Media Stage Card
        Card(
            shape = RoundedCornerShape(28.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp),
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
                        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp),
                    ) {
                        Icon(Icons.Rounded.AddPhotoAlternate, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text(if (st.mediaUri == null) "Vybrat" else "Změnit")
                    }
                }

                if (st.baseBitmap == null) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(216.dp)
                            .clip(RoundedCornerShape(24.dp))
                            .background(MaterialTheme.colorScheme.surfaceContainerHigh)
                            .clickable {
                                mediaPicker.launch(
                                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageAndVideo)
                                )
                            },
                        contentAlignment = Alignment.Center,
                    ) {
                        Column(horizontalAlignment = Alignment.CenterHorizontally) {
                            Surface(
                                shape = RoundedCornerShape(24.dp),
                                color = MaterialTheme.colorScheme.primaryContainer,
                                modifier = Modifier.size(66.dp),
                            ) {
                                Box(contentAlignment = Alignment.Center) {
                                    Icon(
                                        Icons.Rounded.AddPhotoAlternate,
                                        contentDescription = null,
                                        tint = MaterialTheme.colorScheme.onPrimaryContainer,
                                        modifier = Modifier.size(32.dp),
                                    )
                                }
                            }
                            Spacer(Modifier.height(14.dp))
                            Text("Klepni pro výběr fotky / videa", style = MaterialTheme.typography.titleSmall)
                            Text(
                                "Zpracování běží 100% lokálně v telefonu",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                } else {
                    // Toolbar: Znovu / Preview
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
                                Icon(
                                    Icons.AutoMirrored.Rounded.ArrowBack,
                                    contentDescription = null,
                                    modifier = Modifier.size(16.dp),
                                )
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
                                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp),
                            ) {
                                Icon(Icons.Rounded.Refresh, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(4.dp))
                                Text("Znovu")
                            }
                            FilledTonalButton(
                                onClick = { viewModel.runPreviewSwap() },
                                enabled = benchmark.running == null && !st.isGeneratingPreview && !st.isDetecting && !st.isRenderingImage && requiredReady,
                                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 6.dp),
                            ) {
                                if (st.isGeneratingPreview) {
                                    LoadingIndicator(modifier = Modifier.size(20.dp))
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
                                .clip(RoundedCornerShape(20.dp))
                                .background(MaterialTheme.colorScheme.surfaceContainerHigh)
                                .padding(horizontal = 14.dp, vertical = 10.dp),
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

                    // Main Canvas (bounded cleanly inside maxHeight so it never overlaps toolbar or face chips)
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(max = 360.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        if (st.showingPreview && st.previewBitmap != null) {
                            Image(
                                bitmap = st.previewBitmap!!.asImageBitmap(),
                                contentDescription = "Preview",
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .heightIn(max = 360.dp)
                                    .clip(RoundedCornerShape(22.dp))
                                    .clickable {
                                        onOpenLightbox(
                                            LightboxRequest.RenderedImage(
                                                bitmap = st.previewBitmap!!,
                                                title = "Preview",
                                                subtitle = st.previewMeta.takeIf { it.isNotBlank() },
                                            )
                                        )
                                    },
                                contentScale = ContentScale.Fit,
                            )
                        } else {
                            FaceOverlayImage(
                                bitmap = st.baseBitmap!!,
                                faces = st.detectedFaces,
                                isFaceActive = { idx -> st.swapAllFaces || idx in st.selectedTargetFaces },
                                onFaceClick = { viewModel.toggleTargetFace(it) },
                                maxHeight = 360.dp,
                            )
                        }

                        if (st.isDetecting) {
                            Box(
                                modifier = Modifier
                                    .matchParentSize()
                                    .clip(RoundedCornerShape(22.dp))
                                    .background(Color.Black.copy(alpha = 0.42f)),
                                contentAlignment = Alignment.Center,
                            ) {
                                ContainedLoadingIndicator()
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
                                    color = if (active) MaterialTheme.colorScheme.primaryContainer
                                    else MaterialTheme.colorScheme.surfaceContainerHigh,
                                    border = if (active) BorderStroke(1.5.dp, MaterialTheme.colorScheme.primary) else null,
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

        // Source Face Selection Card (with M3 Expressive connected ToggleButtons!)
        Card(
            shape = RoundedCornerShape(28.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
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

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(ButtonGroupDefaults.ConnectedSpaceBetween),
                ) {
                    val modes = SourceMode.entries
                    modes.forEachIndexed { index, mode ->
                        val active = st.sourceMode == mode
                        val label = if (mode == SourceMode.SELECTED) {
                            "${mode.label} (${st.selectedSources.size})"
                        } else mode.label
                        ToggleButton(
                            checked = active,
                            onCheckedChange = { viewModel.setSourceMode(mode) },
                            modifier = Modifier
                                .weight(1f)
                                .semantics { role = Role.RadioButton },
                            shapes = when (index) {
                                0 -> ButtonGroupDefaults.connectedLeadingButtonShapes()
                                modes.lastIndex -> ButtonGroupDefaults.connectedTrailingButtonShapes()
                                else -> ButtonGroupDefaults.connectedMiddleButtonShapes()
                            },
                            colors = ToggleButtonDefaults.toggleButtonColors(
                                containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
                                contentColor = MaterialTheme.colorScheme.onSurfaceVariant,
                                checkedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                                checkedContentColor = MaterialTheme.colorScheme.onPrimaryContainer,
                            ),
                            contentPadding = PaddingValues(horizontal = 6.dp, vertical = 10.dp),
                        ) {
                            Text(label, maxLines = 1, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.labelMedium)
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
                            onLongClick = { onOpenLightbox(LightboxRequest.Source(item)) },
                        )
                    }
                }
            }
        }

        // Quality Presets (Connected ToggleButtons) + Collapsible Advanced + Main CTA
        Card(
            shape = RoundedCornerShape(28.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Text("Kvalita & Render", style = MaterialTheme.typography.titleMedium)
                if (st.isVideo) {
                    Text("Plné rozlišení • každý snímek • měkká maska a sladění barev. První kontrola akcelerace může trvat několik minut.",
                        style = MaterialTheme.typography.bodySmall)
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        Text("HD vylepšení (GFPGAN)", Modifier.weight(1f))
                        Switch(
                            checked = settings.useEnhancer,
                            onCheckedChange = { on -> viewModel.updateAdvanced {
                                it.copy(useEnhancer = on, enhancerBlend = if (on && it.enhancerBlend <= 0f) 0.8f else it.enhancerBlend)
                            } },
                        )
                    }
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(ButtonGroupDefaults.ConnectedSpaceBetween),
                ) {
                    val presets = QualityPreset.entries
                    presets.forEachIndexed { index, preset ->
                        val active = settings.qualityPreset == preset
                        ToggleButton(
                            checked = active,
                            onCheckedChange = { viewModel.applyQualityPreset(preset) },
                            modifier = Modifier
                                .weight(1f)
                                .semantics { role = Role.RadioButton },
                            shapes = when (index) {
                                0 -> ButtonGroupDefaults.connectedLeadingButtonShapes()
                                presets.lastIndex -> ButtonGroupDefaults.connectedTrailingButtonShapes()
                                else -> ButtonGroupDefaults.connectedMiddleButtonShapes()
                            },
                            colors = ToggleButtonDefaults.toggleButtonColors(
                                containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
                                contentColor = MaterialTheme.colorScheme.onSurface,
                                checkedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                                checkedContentColor = MaterialTheme.colorScheme.onPrimaryContainer,
                            ),
                            contentPadding = PaddingValues(horizontal = 6.dp, vertical = 10.dp),
                        ) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                Text(preset.label, style = MaterialTheme.typography.labelLarge)
                                Text(
                                    preset.subtitle,
                                    style = MaterialTheme.typography.bodySmall,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                    }
                }

                if (settings.useEnhancer && !enhancerReady) {
                    Text(
                        "GFPGAN 1.4 FP16 není stažen — stáhni ho v Modely pro plné HD.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.primary,
                    )
                } else if (st.isVideo && settings.useEnhancer && enhancerReady) {
                    Text(
                        "Čas GFPGAN uvidíš samostatně v profilu videa.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }

                // Trigger button opening the Material 3 ModalBottomSheet for Advanced Settings
                Surface(
                    onClick = { advancedOpen = true },
                    shape = RoundedCornerShape(20.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerHigh,
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 16.dp, vertical = 13.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            Icon(
                                Icons.Rounded.Tune,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(20.dp),
                            )
                            Text("Pokročilé nastavení", style = MaterialTheme.typography.titleSmall)
                        }
                        Text(
                            if (settings.useEnhancer) "GFPGAN ${(settings.enhancerBlend * 100).roundToInt()}%" else "Bez GFPGAN",
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }

                if (advancedOpen) {
                    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
                    ModalBottomSheet(
                        onDismissRequest = { advancedOpen = false },
                        sheetState = sheetState,
                        shape = RoundedCornerShape(topStart = 32.dp, topEnd = 32.dp),
                        containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
                    ) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .verticalScroll(rememberScrollState())
                                .padding(horizontal = 20.dp)
                                .navigationBarsPadding()
                                .padding(bottom = 20.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp),
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                                ) {
                                    Icon(
                                        Icons.Rounded.Tune,
                                        contentDescription = null,
                                        tint = MaterialTheme.colorScheme.primary,
                                    )
                                    Text("Pokročilé nastavení", style = MaterialTheme.typography.titleLarge)
                                }
                                IconButton(onClick = { advancedOpen = false }) {
                                    Icon(Icons.Rounded.Close, contentDescription = "Zavřít")
                                }
                            }

                            Surface(
                                shape = RoundedCornerShape(22.dp),
                                color = MaterialTheme.colorScheme.surfaceContainerHigh,
                            ) {
                                Column(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(16.dp),
                                    verticalArrangement = Arrangement.spacedBy(8.dp),
                                ) {
                                    Row(
                                        Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                        verticalAlignment = Alignment.CenterVertically,
                                    ) {
                                        Text("HD Enhancer (GFPGAN)", style = MaterialTheme.typography.titleSmall)
                                        Switch(
                                            checked = settings.useEnhancer,
                                            onCheckedChange = { on -> viewModel.updateAdvanced { it.copy(useEnhancer = on) } },
                                        )
                                    }
                                    Text(
                                        "Síla HD vylepšení: ${(settings.enhancerBlend * 100).roundToInt()}%",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                    Slider(
                                        value = settings.enhancerBlend,
                                        onValueChange = { v -> viewModel.updateAdvanced { it.copy(enhancerBlend = v) } },
                                        valueRange = 0f..1f,
                                        enabled = settings.useEnhancer,
                                    )
                                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))
                                    Text(
                                        "Zjemnění okrajů masky: ${(settings.maskFeather * 100).roundToInt()}%",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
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
                                        Text("Barevné sladění pleti", style = MaterialTheme.typography.titleSmall)
                                        Switch(
                                            enabled = !st.isVideo,
                                            checked = settings.colorMatch,
                                            onCheckedChange = { on -> viewModel.updateAdvanced { it.copy(colorMatch = on) } },
                                        )
                                    }
                                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))
                                    Text(
                                        "Práh detekce obličejů: ${"%.2f".format(settings.detThresh)}",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                    Slider(
                                        value = settings.detThresh,
                                        onValueChange = { v -> viewModel.updateAdvanced { it.copy(detThresh = v) } },
                                        valueRange = 0.2f..0.9f,
                                    )
                                }
                            }

                            Surface(
                                shape = RoundedCornerShape(22.dp),
                                color = MaterialTheme.colorScheme.surfaceContainerHigh,
                            ) {
                                Column(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(16.dp),
                                    verticalArrangement = Arrangement.spacedBy(8.dp),
                                ) {
                                    Text("Video", style = MaterialTheme.typography.titleSmall)
                                    Text(
                                        "Bitrate videa: ${settings.videoBitrateMbps} Mbps",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                    Slider(
                                        value = settings.videoBitrateMbps.toFloat(),
                                        onValueChange = { v -> viewModel.updateAdvanced { it.copy(videoBitrateMbps = v.roundToInt()) } },
                                        valueRange = 4f..24f,
                                    )
                                }
                            }

                            Button(
                                onClick = { advancedOpen = false },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(50.dp),
                                shapes = ButtonDefaults.shapes(),
                            ) {
                                Text("Hotovo", style = MaterialTheme.typography.labelLarge)
                            }
                        }
                    }
                }

                Button(
                    onClick = {
                        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q &&
                            ctx.checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED
                        ) {
                            galleryPermission.launch(Manifest.permission.WRITE_EXTERNAL_STORAGE)
                        } else viewModel.startKirkify()
                    },
                    enabled = benchmark.running == null && st.mediaUri != null && requiredReady && !st.isRenderingImage &&
                        !st.isPreparingVideo && !st.isDetecting && !st.isGeneratingPreview &&
                        videoJob.status != VideoJobStatus.RUNNING,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(58.dp),
                    shapes = ButtonDefaults.shapes(),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = MaterialTheme.colorScheme.primaryContainer,
                        contentColor = MaterialTheme.colorScheme.onPrimaryContainer,
                    ),
                ) {
                    if (st.isRenderingImage || st.isPreparingVideo) {
                        LoadingIndicator(
                            modifier = Modifier.size(26.dp),
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                        )
                        Spacer(Modifier.width(10.dp))
                        Text(if (st.isPreparingVideo) "Připravuji video • ${backendStatus}" else "Zpracovávám…")
                    } else {
                        Icon(Icons.Rounded.AutoAwesome, contentDescription = null)
                        Spacer(Modifier.width(8.dp))
                        Text(if (benchmark.running != null) "Probíhá test rychlosti" else "Spustit Kirkify", style = MaterialTheme.typography.labelLarge)
                    }
                }
            }
        }

        // Image Result Card
        st.outputImageBitmap?.let { outBmp ->
            Card(
                shape = RoundedCornerShape(28.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
                border = BorderStroke(1.5.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.55f)),
            ) {
                Column(
                    Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Text(
                        if (st.imageSaved) "Obrázek uložen do galerie" else "Uložení do galerie selhalo. Obrázek můžeš sdílet.",
                        style = MaterialTheme.typography.titleMedium,
                    )
                    Image(
                        bitmap = outBmp.asImageBitmap(),
                        contentDescription = "Hotový obrázek",
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(max = 360.dp)
                            .clip(RoundedCornerShape(20.dp))
                            .clickable {
                                onOpenLightbox(
                                    LightboxRequest.RenderedImage(
                                        bitmap = outBmp,
                                        title = "Kirknutý obrázek",
                                        subtitle = if (st.imageSaved) "Uloženo do galerie" else null,
                                        shareFile = st.outputImageFile,
                                    )
                                )
                            },
                        contentScale = ContentScale.Fit,
                    )
                    st.outputImageFile?.let { file ->
                        Button(
                            onClick = { xyz.nexpid.kirkify.data.MediaRepository.shareFile(ctx, file, "image/png") },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(50.dp),
                        ) {
                            Icon(Icons.Rounded.Share, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp))
                            Text("Sdílet obrázek")
                        }
                    }
                }
            }
        }

        // Active / Finished Video Job Card with M3 Expressive wavy progress & stable preview frame
        if (videoJob.status != VideoJobStatus.IDLE) {
            Card(
                shape = RoundedCornerShape(28.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
            ) {
                Column(
                    Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Row(
                        Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            when (videoJob.status) {
                                VideoJobStatus.RUNNING -> "Renderuji video (${(videoJob.progress * 100).toInt()}%)"
                                VideoJobStatus.COMPLETED -> if (videoJob.gallerySaved) "Video uloženo do galerie"
                                else "Uložení do galerie selhalo. Video můžeš sdílet."
                                VideoJobStatus.CANCELLED -> "Zrušeno"
                                VideoJobStatus.FAILED -> "Render selhal"
                                VideoJobStatus.IDLE -> ""
                            },
                            style = MaterialTheme.typography.titleMedium,
                        )
                        if (videoJob.status == VideoJobStatus.RUNNING) {
                            OutlinedButton(
                                onClick = { viewModel.cancelVideoRender() },
                                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp),
                            ) { Text("Zrušit") }
                        }
                    }

                    LinearWavyProgressIndicator(
                        progress = { videoJob.progress },
                        modifier = Modifier.fillMaxWidth(),
                    )

                    Text(
                        buildString {
                            append("Snímky: ${videoJob.processedFrames}/${videoJob.totalFrames.takeIf { it > 0 } ?: "?"}")
                            if (videoJob.fpsSpeed > 0f) append(" • ${"%.1f".format(videoJob.fpsSpeed)} FPS")
                            if (videoJob.status == VideoJobStatus.RUNNING && videoJob.etaSeconds > 0f) {
                                append(" • ETA ${videoJob.etaSeconds.toInt()}s")
                            }
                            if (videoJob.aiBackend.isNotBlank()) append(" • ${videoJob.aiBackend}")
                            if (videoJob.encoderName.isNotBlank()) append(" • ${videoJob.encoderName}")
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )

                    if (videoJob.status == VideoJobStatus.RUNNING) {
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(220.dp)
                                .clip(RoundedCornerShape(20.dp))
                                .background(MaterialTheme.colorScheme.surfaceContainerHigh),
                            contentAlignment = Alignment.Center,
                        ) {
                            videoJob.lastPreview?.let { bmp ->
                                Image(
                                    bitmap = bmp.asImageBitmap(),
                                    contentDescription = "Živý náhled",
                                    modifier = Modifier.fillMaxSize(),
                                    contentScale = ContentScale.Fit,
                                )
                            } ?: ContainedLoadingIndicator()
                        }
                    }

                    if (videoJob.timings.isNotEmpty()) {
                        Text(
                            videoJob.timings,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }

                    videoJob.error?.let {
                        Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
                    }

                    if (videoJob.status == VideoJobStatus.COMPLETED && videoJob.outputFile != null) {
                        Button(
                            onClick = { xyz.nexpid.kirkify.data.MediaRepository.shareFile(ctx, videoJob.outputFile!!, "video/mp4") },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(50.dp),
                        ) {
                            Icon(Icons.Rounded.Share, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp))
                            Text("Sdílet video")
                        }
                        Button(
                            onClick = {
                                val file = videoJob.outputFile!!
                                val csv = java.io.File(file.parentFile, file.nameWithoutExtension + ".csv")
                                if (csv.isFile) viewModel.shareOutput(csv, "text/csv")
                            },
                            modifier = Modifier.fillMaxWidth(),
                        ) { Text("Sdílet profil výkonu (CSV bez fotek)") }
                    }
                }
            }
        }

        Spacer(Modifier.height(104.dp))
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun QuickSourceTile(
    item: SourceFaceItem,
    active: Boolean,
    onClick: () -> Unit,
    onLongClick: () -> Unit,
) {
    val thumb by sourceThumbnail(item)
    val haptic = LocalHapticFeedback.current

    Box(
        modifier = Modifier
            .size(72.dp)
            .clip(RoundedCornerShape(20.dp))
            .background(MaterialTheme.colorScheme.surfaceContainerHigh)
            .border(
                width = if (active) 2.5.dp else 0.dp,
                color = if (active) MaterialTheme.colorScheme.primary else Color.Transparent,
                shape = RoundedCornerShape(20.dp),
            )
            .combinedClickable(
                onClick = onClick,
                onLongClick = {
                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                    onLongClick()
                },
            ),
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
                .background(Color.Black.copy(alpha = 0.56f))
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
