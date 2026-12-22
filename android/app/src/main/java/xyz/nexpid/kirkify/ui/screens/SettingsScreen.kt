package xyz.nexpid.kirkify.ui.screens

import android.os.Build
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonGroupDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.LinearWavyProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.ToggleButton
import androidx.compose.material3.ToggleButtonDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import xyz.nexpid.kirkify.data.DownloadStatus
import xyz.nexpid.kirkify.data.ModelUiState
import xyz.nexpid.kirkify.data.ModelSpec
import xyz.nexpid.kirkify.service.VideoJobStatus
import xyz.nexpid.kirkify.engine.AiBackend
import xyz.nexpid.kirkify.engine.CpuPlan
import xyz.nexpid.kirkify.ui.MainViewModel
import xyz.nexpid.kirkify.ui.theme.ThemeMode

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
fun SettingsScreen(viewModel: MainViewModel) {
    val models by viewModel.modelStates.collectAsState()
    val settings by viewModel.settings.collectAsState()
    val activeBackend by viewModel.activeBackend.collectAsState()
    val benchmark by viewModel.benchmark.collectAsState()
    val studio by viewModel.studio.collectAsState()
    val video by viewModel.videoJobState.collectAsState()
    val testing = benchmark.running != null
    val busy = studio.isDetecting || studio.isGeneratingPreview || studio.isRenderingImage ||
        studio.isPreparingVideo || video.status == VideoJobStatus.RUNNING
    val swapReady = listOf(ModelSpec.INSWAPPER_128, ModelSpec.DET_500M).all { required ->
        models.any { it.spec == required && it.status == DownloadStatus.INSTALLED }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        // Model Manager Card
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
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(Modifier.weight(1f)) {
                        Text("Správce AI modelů", style = MaterialTheme.typography.titleMedium)
                        Text(
                            "Pro HD stáhni také GFPGAN.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Button(
                        onClick = { viewModel.downloadRecommendedModels() },
                        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
                    ) { Text("Stáhnout vše") }
                }

                if (models.any { it.spec.required && it.status != DownloadStatus.INSTALLED }) {
                    OutlinedButton(
                        onClick = { viewModel.downloadRecommendedModels(requiredOnly = true) },
                        enabled = models.any { it.spec.required && it.status in listOf(DownloadStatus.NOT_INSTALLED, DownloadStatus.ERROR) },
                        modifier = Modifier.fillMaxWidth(),
                    ) { Text("Stáhnout jen povinné modely") }
                }

                models.forEach { m ->
                    ModelRowCard(
                        model = m,
                        canDelete = !testing && !busy,
                        onDownload = { viewModel.downloadModel(m.spec) },
                        onCancel = { viewModel.cancelModelDownload(m.spec) },
                        onDelete = { viewModel.deleteModel(m.spec) },
                    )
                }
            }
        }

        // Hardware Acceleration Card
        Card(
            shape = RoundedCornerShape(28.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                val activeThreads = CpuPlan.resolveThreads(settings.cpuThreads)
                val isQualcomm = (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                    Build.SOC_MANUFACTURER.contains("Qualcomm", ignoreCase = true)) ||
                    Build.HARDWARE.contains("qcom", ignoreCase = true)
                val visibleBackends = buildList {
                    add(AiBackend.AUTO)
                    add(AiBackend.CPU)
                    add(AiBackend.XNNPACK)
                    add(AiBackend.GPU_FP16)
                    add(AiBackend.GPU)
                    if (isQualcomm) add(AiBackend.QNN)
                }
                val resultsByBackend = benchmark.results.associateBy { it.backend }
                val fastestBackend = benchmark.fastest?.backend

                Text("Hardware akcelerace (ONNX)", style = MaterialTheme.typography.titleMedium)
                Text(
                    "Aktivní: $activeBackend • CPU vlákna: ${activeThreads}t • Video: HW MediaCodec",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )

                Text("Počet CPU vláken", style = MaterialTheme.typography.labelLarge)
                val threadOptions = CpuPlan.threadOptions()
                Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(ButtonGroupDefaults.ConnectedSpaceBetween),
                ) {
                    threadOptions.forEachIndexed { index, option ->
                        val active = settings.cpuThreads == option
                        val label = if (option == 0) "Auto (${CpuPlan.threads})" else "$option"
                        ToggleButton(
                            checked = active,
                            onCheckedChange = { viewModel.setCpuThreads(option) },
                            enabled = !testing && !busy,
                            modifier = Modifier
                                .weight(1f)
                                .semantics { role = Role.RadioButton },
                            shapes = when (index) {
                                0 -> ButtonGroupDefaults.connectedLeadingButtonShapes()
                                threadOptions.lastIndex -> ButtonGroupDefaults.connectedTrailingButtonShapes()
                                else -> ButtonGroupDefaults.connectedMiddleButtonShapes()
                            },
                            colors = ToggleButtonDefaults.toggleButtonColors(
                                containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
                                contentColor = MaterialTheme.colorScheme.onSurfaceVariant,
                                checkedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                                checkedContentColor = MaterialTheme.colorScheme.onPrimaryContainer,
                            ),
                            contentPadding = PaddingValues(horizontal = 4.dp, vertical = 8.dp),
                        ) {
                            Text(label, style = MaterialTheme.typography.labelMedium, maxLines = 1)
                        }
                    }
                }

                Text(
                    "Test porovná rychlost a kvalitu INSwapperu napříč všemi režimy níže (s krátkou pauzou mezi testy kvůli zahřívání).",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                if (testing) {
                    Row(
                        Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text("Testuji ${benchmark.running?.label}…", style = MaterialTheme.typography.titleSmall)
                        OutlinedButton(onClick = viewModel::cancelBenchmark) { Text("Zastavit") }
                    }
                } else {
                    OutlinedButton(
                        onClick = viewModel::startBenchmark,
                        enabled = swapReady && !busy,
                        modifier = Modifier.fillMaxWidth(),
                    ) { Text(if (swapReady) "Porovnat rychlost (${activeThreads}t)" else "Pro test stáhni INSwapper a detektor") }
                }
                benchmark.message?.let {
                    Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
                }
                benchmark.fastest?.let { fastest ->
                    val alreadyUsing = settings.aiBackend == fastest.backend
                    Button(
                        onClick = { viewModel.setAiBackend(fastest.backend) },
                        enabled = !busy && !alreadyUsing,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        val action = if (alreadyUsing) "Používáš nejrychlejší:" else "Použít nejrychlejší:"
                        Text("$action ${fastest.backend.label}")
                    }
                }
                visibleBackends.forEach { backend ->
                    val res = resultsByBackend[backend]
                    val isWinner = fastestBackend == backend
                    val isTestingThis = benchmark.running == backend
                    Surface(
                        onClick = { viewModel.setAiBackend(backend) },
                        enabled = !testing && !busy,
                        shape = RoundedCornerShape(20.dp),
                        color = if (settings.aiBackend == backend) {
                            MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.55f)
                        } else MaterialTheme.colorScheme.surfaceContainerHigh,
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 10.dp, vertical = 10.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            RadioButton(
                                selected = settings.aiBackend == backend,
                                enabled = !testing && !busy,
                                onClick = { viewModel.setAiBackend(backend) },
                            )
                            Column(
                                modifier = Modifier.weight(1f),
                                verticalArrangement = Arrangement.spacedBy(2.dp),
                            ) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Text(backend.label, style = MaterialTheme.typography.labelLarge)
                                    when {
                                        isTestingThis -> Text(
                                            "Měřím…",
                                            style = MaterialTheme.typography.labelMedium,
                                            color = MaterialTheme.colorScheme.primary,
                                        )
                                        res?.nanos != null -> {
                                            val ms = res.nanos / 1e6
                                            val fps = 1000.0 / ms.coerceAtLeast(0.1)
                                            val spread = res.spreadNanos?.let { " ±%.0f".format(it / 1e6) }.orEmpty()
                                            Text(
                                                "%.0f ms%s • %.2f FPS".format(ms, spread, fps),
                                                style = MaterialTheme.typography.labelMedium,
                                                color = when {
                                                    res.reason != null -> MaterialTheme.colorScheme.error
                                                    isWinner -> MaterialTheme.colorScheme.primary
                                                    else -> MaterialTheme.colorScheme.onSurfaceVariant
                                                },
                                            )
                                        }
                                        res?.reason != null -> Text(
                                            res.reason,
                                            style = MaterialTheme.typography.labelMedium,
                                            color = MaterialTheme.colorScheme.error,
                                        )
                                    }
                                }
                                Text(
                                    if (backend == AiBackend.AUTO && fastestBackend != null) {
                                        "Ověřeno: vybere ${fastestBackend.label}"
                                    } else backend.description,
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                                if (res != null) {
                                    val meta = listOfNotNull(
                                        if (isWinner) "Nejrychlejší" else null,
                                        res.reason,
                                        res.nodes,
                                    ).joinToString(" • ")
                                    if (meta.isNotEmpty()) {
                                        Text(
                                            meta,
                                            style = MaterialTheme.typography.bodySmall,
                                            color = if (res.reason != null) MaterialTheme.colorScheme.error
                                            else MaterialTheme.colorScheme.onSurfaceVariant,
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Theme & Material You Card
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
                Text("Vzhled (Material 3 Expressive)", style = MaterialTheme.typography.titleMedium)

                val options = listOf(
                    ThemeMode.SYSTEM to "Systém",
                    ThemeMode.DARK to "Tmavý",
                    ThemeMode.LIGHT to "Světlý",
                )
                Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(ButtonGroupDefaults.ConnectedSpaceBetween),
                ) {
                    options.forEachIndexed { index, (mode, label) ->
                        val active = settings.themeMode == mode
                        ToggleButton(
                            checked = active,
                            onCheckedChange = { viewModel.setThemeMode(mode) },
                            modifier = Modifier
                                .weight(1f)
                                .semantics { role = Role.RadioButton },
                            shapes = when (index) {
                                0 -> ButtonGroupDefaults.connectedLeadingButtonShapes()
                                options.lastIndex -> ButtonGroupDefaults.connectedTrailingButtonShapes()
                                else -> ButtonGroupDefaults.connectedMiddleButtonShapes()
                            },
                            colors = ToggleButtonDefaults.toggleButtonColors(
                                containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
                                contentColor = MaterialTheme.colorScheme.onSurfaceVariant,
                                checkedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                                checkedContentColor = MaterialTheme.colorScheme.onPrimaryContainer,
                            ),
                        ) {
                            Text(label, style = MaterialTheme.typography.labelMedium)
                        }
                    }
                }

                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    Row(
                        Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(Modifier.weight(1f)) {
                            Text("Dynamic Color (Material You)", style = MaterialTheme.typography.labelLarge)
                            Text(
                                "Přizpůsobí barvy podle tapety (vypnuto = #4a36dd)",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        Switch(
                            checked = settings.dynamicColor,
                            onCheckedChange = { viewModel.setDynamicColor(it) },
                        )
                    }
                }
            }
        }

        // Device Diagnostics Card
        Card(
            shape = RoundedCornerShape(28.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
        ) {
            Column(
                Modifier
                    .fillMaxWidth()
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Text("Diagnostika zařízení", style = MaterialTheme.typography.titleMedium)
                Text(
                    "Zařízení: ${Build.MANUFACTURER} ${Build.MODEL}",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Text(
                    "Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT}) • ${CpuPlan.availableCores} jader (aktivní ${CpuPlan.resolveThreads(settings.cpuThreads)}t)",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Text(
                    "ABI: ${Build.SUPPORTED_ABIS.joinToString(", ")}",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }

        Spacer(Modifier.height(104.dp))
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun ModelRowCard(
    model: ModelUiState,
    canDelete: Boolean,
    onDownload: () -> Unit,
    onCancel: () -> Unit,
    onDelete: () -> Unit,
) {
    Surface(
        shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
    ) {
        Column(
            Modifier
                .fillMaxWidth()
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Row(
                Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(Modifier.weight(1f)) {
                    Text(model.spec.displayName, style = MaterialTheme.typography.labelLarge)
                    Text(
                        "${if (model.spec.required) "Povinný" else "Volitelný"} • ~${model.spec.approxSizeMb} MB",
                        style = MaterialTheme.typography.bodySmall,
                        color = if (model.status == DownloadStatus.INSTALLED) MaterialTheme.colorScheme.primary
                        else MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                when (model.status) {
                    DownloadStatus.NOT_INSTALLED, DownloadStatus.ERROR -> {
                        Button(
                            onClick = onDownload,
                            contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp),
                        ) { Text("Stáhnout") }
                    }
                    DownloadStatus.DOWNLOADING -> {
                        OutlinedButton(
                            onClick = onCancel,
                            contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp),
                        ) { Text("Zrušit") }
                    }
                    DownloadStatus.INSTALLED -> {
                        TextButton(onClick = onDelete, enabled = canDelete) { Text("Smazat") }
                    }
                }
            }
            Text(
                model.spec.description,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            if (model.status == DownloadStatus.DOWNLOADING) {
                LinearWavyProgressIndicator(
                    progress = { model.progress },
                    modifier = Modifier.fillMaxWidth(),
                )
                Text(
                    "${(model.progress * 100).toInt()}% • ${"%.1f".format(model.speedMbps)} MB/s",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            model.error?.let {
                Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
            }
        }
    }
}
