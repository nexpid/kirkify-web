package xyz.nexpid.kirkify.ui.screens

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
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
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.Delete
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ContainedLoadingIndicator
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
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
import androidx.compose.ui.window.Dialog
import xyz.nexpid.kirkify.data.MediaRepository
import xyz.nexpid.kirkify.data.SourceFaceItem
import xyz.nexpid.kirkify.data.ThumbnailCache
import xyz.nexpid.kirkify.ui.MainViewModel
import xyz.nexpid.kirkify.ui.components.FaceOverlayImage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
fun FacesScreen(viewModel: MainViewModel) {
    val customs by viewModel.customSources.collectAsState()
    val builtins by viewModel.builtinSources.collectAsState()
    val studio by viewModel.studio.collectAsState()
    val inspector by viewModel.inspector.collectAsState()

    val picker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickMultipleVisualMedia(),
    ) { uris ->
        uris.forEach { viewModel.addCustomSource(it) }
    }

    LazyVerticalGrid(
        columns = GridCells.Adaptive(minSize = 152.dp),
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 16.dp, end = 16.dp, top = 12.dp, bottom = 112.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        item(span = { GridItemSpan(maxLineSpan) }) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(Modifier.weight(1f)) {
                    Text("Knihovna obličejů", style = MaterialTheme.typography.titleLarge)
                    Text(
                        "Klepnutím vybereš obličeje k průměrování",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Button(
                    onClick = {
                        picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                    },
                    shape = CircleShape,
                ) {
                    Icon(Icons.Rounded.Add, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(4.dp))
                    Text("Přidat")
                }
            }
        }

        if (customs.isNotEmpty()) {
            item(span = { GridItemSpan(maxLineSpan) }) {
                Text(
                    "Vlastní fotky",
                    style = MaterialTheme.typography.titleSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            items(customs, key = { it.id }) { item ->
                val count = studio.selectedSources.count { it.sourceId == item.id }
                SourceLibraryCard(
                    item = item,
                    selectedCount = count,
                    onClick = { viewModel.openSourceInspector(item) },
                    onDelete = { viewModel.deleteCustomSource(item.id) },
                )
            }
        }

        item(span = { GridItemSpan(maxLineSpan) }) {
            Text(
                "Výchozí Kirks",
                style = MaterialTheme.typography.titleSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        items(builtins, key = { it.id }) { item ->
            val count = studio.selectedSources.count { it.sourceId == item.id }
            SourceLibraryCard(
                item = item,
                selectedCount = count,
                onClick = { viewModel.openSourceInspector(item) },
                onDelete = null,
            )
        }
    }

    // Face Inspector Dialog with rounded translucent rectangles
    inspector?.let { insp ->
        Dialog(onDismissRequest = { viewModel.closeSourceInspector() }) {
            Card(
                shape = RoundedCornerShape(28.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(18.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Text(insp.item.name, style = MaterialTheme.typography.titleMedium)
                    Text(
                        "Klepni na průsvitný obdélník pro výběr obličeje",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )

                    if (insp.bitmap != null) {
                        Box(contentAlignment = Alignment.Center) {
                            FaceOverlayImage(
                                bitmap = insp.bitmap,
                                faces = insp.faces,
                                isFaceActive = { idx ->
                                    studio.selectedSources.any { it.sourceId == insp.item.id && it.faceIndex == idx }
                                },
                                onFaceClick = { idx -> viewModel.toggleSourceSelection(insp.item.id, idx) },
                                maxHeight = 320.dp,
                                sourceStyle = true,
                            )
                            if (insp.isLoading) {
                                ContainedLoadingIndicator()
                            }
                        }
                    } else if (insp.isLoading) {
                        Box(
                            Modifier
                                .fillMaxWidth()
                                .height(180.dp),
                            contentAlignment = Alignment.Center,
                        ) { ContainedLoadingIndicator() }
                    }

                    insp.error?.let {
                        Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
                    }

                    Button(
                        onClick = { viewModel.closeSourceInspector() },
                        shape = CircleShape,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text("Hotovo")
                    }
                }
            }
        }
    }
}

@Composable
private fun SourceLibraryCard(
    item: SourceFaceItem,
    selectedCount: Int,
    onClick: () -> Unit,
    onDelete: (() -> Unit)?,
) {
    val ctx = LocalContext.current
    val cacheKey = "lib_${item.id}"
    val cached = remember(cacheKey) { ThumbnailCache.get(cacheKey) }
    val bmp by produceState<Bitmap?>(initialValue = cached, key1 = cacheKey) {
        if (value != null) return@produceState
        value = withContext(Dispatchers.IO) {
            runCatching {
                when {
                    item.assetPath != null -> ctx.assets.open(item.assetPath).use { BitmapFactory.decodeStream(it) }
                    item.filePath != null -> BitmapFactory.decodeFile(item.filePath)
                    else -> null
                }?.let { MediaRepository.scaleDownIfNeeded(it, 360) }
            }.getOrNull()?.also { ThumbnailCache.put(cacheKey, it) }
        }
    }

    Card(
        onClick = onClick,
        shape = RoundedCornerShape(24.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
        border = if (selectedCount > 0) BorderStroke(2.dp, MaterialTheme.colorScheme.primary) else null,
    ) {
        Column {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .aspectRatio(1f)
                    .background(MaterialTheme.colorScheme.surfaceVariant),
            ) {
                bmp?.let {
                    Image(
                        bitmap = it.asImageBitmap(),
                        contentDescription = item.name,
                        contentScale = ContentScale.Crop,
                        modifier = Modifier.fillMaxSize(),
                    )
                }
                if (item.isHd) {
                    Surface(
                        shape = CircleShape,
                        color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.94f),
                        modifier = Modifier
                            .align(Alignment.TopStart)
                            .padding(8.dp),
                    ) {
                        Text(
                            "HD",
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.ExtraBold,
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                        )
                    }
                }
            }
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 10.dp, vertical = 8.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(Modifier.weight(1f)) {
                    Text(
                        item.name,
                        style = MaterialTheme.typography.labelLarge,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    if (selectedCount > 0) {
                        Text(
                            "Vybráno ($selectedCount)",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.primary,
                        )
                    }
                }
                if (onDelete != null) {
                    IconButton(onClick = onDelete, modifier = Modifier.size(30.dp)) {
                        Icon(
                            Icons.Rounded.Delete,
                            contentDescription = "Smazat",
                            tint = MaterialTheme.colorScheme.error,
                            modifier = Modifier.size(18.dp),
                        )
                    }
                }
            }
        }
    }
}
