package xyz.nexpid.kirkify

import androidx.compose.ui.res.stringResource
import androidx.core.graphics.withSave
import android.Manifest
import android.animation.Animator
import android.animation.AnimatorListenerAdapter
import android.animation.ValueAnimator
import android.content.pm.PackageManager
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Path
import android.os.Build
import android.os.Bundle
import android.view.View
import android.view.ViewGroup
import android.view.animation.PathInterpolator
import android.widget.FrameLayout
import kotlin.math.hypot
import kotlin.math.max
import androidx.activity.BackEventCompat
import androidx.activity.ComponentActivity
import androidx.activity.compose.PredictiveBackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.PagerState
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.Face
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.viewmodel.compose.viewModel
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch
import xyz.nexpid.kirkify.data.MediaRepository
import xyz.nexpid.kirkify.ui.MainViewModel
import xyz.nexpid.kirkify.ui.components.ImageLightboxOverlay
import xyz.nexpid.kirkify.ui.components.LightboxRequest
import xyz.nexpid.kirkify.ui.screens.FacesScreen
import xyz.nexpid.kirkify.ui.screens.SettingsScreen
import xyz.nexpid.kirkify.ui.screens.StudioScreen
import xyz.nexpid.kirkify.ui.theme.KirkifyTheme

private data class NavTab(val label: String, val icon: ImageVector)

class MainActivity : ComponentActivity() {

    private val notifPermLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) {}

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            installExpressiveSplashExit()
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED
            ) {
                notifPermLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
            }
        }

        setContent {
            val vm: MainViewModel = viewModel()
            val settings by vm.settings.collectAsState()
            KirkifyTheme(
                themeMode = settings.themeMode,
                dynamicColor = settings.dynamicColor,
            ) {
                KirkifyRoot(vm)
            }
        }
    }

    @androidx.annotation.RequiresApi(Build.VERSION_CODES.S)
    private fun installExpressiveSplashExit() {
        splashScreen.setOnExitAnimationListener { splashView ->
            val emphasizedDecel = PathInterpolator(0.05f, 0.7f, 0.1f, 1.0f)
            val emphasizedAccel = PathInterpolator(0.3f, 0.0f, 0.8f, 0.15f)
            val irisInterp = PathInterpolator(0.2f, 0.0f, 0.0f, 1.0f)

            val w = splashView.width.toFloat().coerceAtLeast(1f)
            val h = splashView.height.toFloat().coerceAtLeast(1f)
            val icon = splashView.iconView

            val cx = if (icon != null && icon.width > 0) icon.x + icon.width / 2f else w / 2f
            val cy = if (icon != null && icon.height > 0) icon.y + icon.height / 2f else h / 2f
            val maxRadius = max(
                max(hypot(cx, cy), hypot(w - cx, cy)),
                max(hypot(cx, h - cy), hypot(w - cx, h - cy)),
            )

            // Replace flat splash background with a GPU-accelerated expanding circular iris hole
            val bgColor = ContextCompat.getColor(this, R.color.splash_bg)
            val cutoutPath = Path()
            var revealRadius = 0f
            val irisView = object : View(this) {
                override fun onDraw(canvas: Canvas) {
                    if (revealRadius > 0f) {
                        cutoutPath.rewind()
                        cutoutPath.addCircle(cx, cy, revealRadius, Path.Direction.CW)
                        canvas.withSave {
                            clipOutPath(cutoutPath)
                            drawColor(bgColor)
                        }
                    } else {
                        canvas.drawColor(bgColor)
                    }
                }
            }
            splashView.setBackgroundColor(Color.TRANSPARENT)
            splashView.addView(
                irisView,
                0,
                FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.MATCH_PARENT,
                ),
            )

            // Subtle scale-in settle on the Compose root underneath
            val contentRoot = findViewById<View>(android.R.id.content)
            contentRoot?.apply {
                scaleX = 0.94f
                scaleY = 0.94f
                animate()
                    .scaleX(1f)
                    .scaleY(1f)
                    .setDuration(460L)
                    .setInterpolator(emphasizedDecel)
                    .start()
            }

            // Icon pops outward and fades as the iris bursts open
            icon?.animate()
                ?.scaleX(1.35f)
                ?.scaleY(1.35f)
                ?.alpha(0f)
                ?.setDuration(240L)
                ?.setInterpolator(emphasizedAccel)
                ?.start()

            var removed = false
            fun finishSplash() {
                if (removed) return
                removed = true
                contentRoot?.apply {
                    scaleX = 1f
                    scaleY = 1f
                }
                splashView.remove()
            }

            ValueAnimator.ofFloat(0f, 1f).apply {
                duration = 480L
                startDelay = 60L
                interpolator = irisInterp
                addUpdateListener { anim ->
                    val frac = anim.animatedValue as Float
                    revealRadius = frac * maxRadius
                    irisView.invalidate()
                }
                addListener(object : AnimatorListenerAdapter() {
                    override fun onAnimationEnd(animation: Animator) = finishSplash()
                    override fun onAnimationCancel(animation: Animator) = finishSplash()
                })
                start()
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun KirkifyRoot(viewModel: MainViewModel) {
    val tabs = remember {
        listOf(
            NavTab("Studio", Icons.Rounded.AutoAwesome),
            NavTab("Obličeje", Icons.Rounded.Face),
            NavTab("Modely", Icons.Rounded.Memory),
        )
    }
    val pagerState = rememberPagerState(initialPage = 0, pageCount = { tabs.size })
    val scope = rememberCoroutineScope()
    val ctx = LocalContext.current
    val density = LocalDensity.current
    val studio by viewModel.studio.collectAsState()
    val snackbarHostState = remember { SnackbarHostState() }
    var lightboxRequest by remember { mutableStateOf<LightboxRequest?>(null) }

    val tabBackProgress = remember { Animatable(0f) }
    var tabBackDirection by remember { mutableFloatStateOf(1f) }
    val tabBackShiftPx = with(density) { 28.dp.toPx() }

    // Predictive Back on non-Studio tabs (Obličeje / Modely -> Studio)
    PredictiveBackHandler(enabled = lightboxRequest == null && pagerState.currentPage != 0) { progressFlow ->
        try {
            progressFlow.collect { event ->
                tabBackDirection = if (event.swipeEdge == BackEventCompat.EDGE_LEFT) 1f else -1f
                tabBackProgress.snapTo(event.progress.coerceIn(0f, 1f))
            }
            scope.launch {
                launch {
                    tabBackProgress.animateTo(
                        0f,
                        animationSpec = spring(
                            dampingRatio = 0.9f,
                            stiffness = Spring.StiffnessMediumLow,
                        ),
                    )
                }
                pagerState.animateScrollToPage(0)
            }
        } catch (_: CancellationException) {
            scope.launch {
                tabBackProgress.animateTo(
                    0f,
                    animationSpec = spring(
                        dampingRatio = Spring.DampingRatioMediumBouncy,
                        stiffness = Spring.StiffnessMedium,
                    ),
                )
            }
        }
    }

    LaunchedEffect(studio.message, studio.error) {
        studio.message?.let {
            snackbarHostState.showSnackbar(it)
            viewModel.clearBannerMessages()
        }
        studio.error?.let {
            snackbarHostState.showSnackbar(it)
            viewModel.clearBannerMessages()
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {
        Scaffold(
            containerColor = MaterialTheme.colorScheme.background,
            topBar = {
                CenterAlignedTopAppBar(
                    title = {
                        Surface(
                            shape = CircleShape,
                            color = MaterialTheme.colorScheme.surfaceContainerHigh,
                        ) {
                            Text(
                                stringResource(R.string.app_name),
                                style = MaterialTheme.typography.titleMedium,
                                modifier = Modifier.padding(horizontal = 18.dp, vertical = 7.dp),
                            )
                        }
                    },
                    colors = TopAppBarDefaults.topAppBarColors(
                        containerColor = MaterialTheme.colorScheme.background,
                    ),
                )
            },
            snackbarHost = {
                SnackbarHost(
                    hostState = snackbarHostState,
                    modifier = Modifier
                        .navigationBarsPadding()
                        .padding(bottom = 86.dp),
                )
            },
        ) { innerPadding ->
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(top = innerPadding.calculateTopPadding()),
            ) {
                val backFrac = tabBackProgress.value
                // Native swipeable HorizontalPager keeping all 3 tabs alive for zero-lag switching
                HorizontalPager(
                    state = pagerState,
                    beyondViewportPageCount = 2,
                    modifier = Modifier
                        .fillMaxSize()
                        .graphicsLayer {
                            if (backFrac > 0.001f) {
                                val s = 1f - backFrac * 0.08f
                                scaleX = s
                                scaleY = s
                                translationX = tabBackDirection * backFrac * tabBackShiftPx
                                alpha = 1f - backFrac * 0.14f
                                shape = RoundedCornerShape((backFrac * 28f).dp)
                                clip = true
                            }
                        },
                ) { page ->
                    when (page) {
                        0 -> StudioScreen(
                            viewModel = viewModel,
                            onNavigateToModels = { scope.launch { pagerState.animateScrollToPage(2) } },
                            onNavigateToFaces = { scope.launch { pagerState.animateScrollToPage(1) } },
                            onOpenLightbox = { lightboxRequest = it },
                        )
                        1 -> FacesScreen(viewModel = viewModel)
                        2 -> SettingsScreen(viewModel = viewModel)
                    }
                }

                // Smooth finger-tracking Material 3 Expressive Floating Pill Navigation Bar
                FloatingExpressiveNavBar(
                    tabs = tabs,
                    pagerState = pagerState,
                    backToStartProgress = backFrac,
                    onSelect = { target ->
                        scope.launch { pagerState.animateScrollToPage(target) }
                    },
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .navigationBarsPadding()
                        .padding(bottom = 16.dp),
                )
            }
        }

        ImageLightboxOverlay(
            request = lightboxRequest,
            isSourceSelected = { id -> studio.selectedSources.any { it.sourceId == id } },
            onToggleSource = { id -> viewModel.toggleSourceSelection(id, 0) },
            onShareFile = { file -> MediaRepository.shareFile(ctx, file, "image/png") },
            onDismiss = { lightboxRequest = null },
        )
    }
}

@Composable
private fun FloatingExpressiveNavBar(
    tabs: List<NavTab>,
    pagerState: PagerState,
    backToStartProgress: Float,
    onSelect: (Int) -> Unit,
    modifier: Modifier = Modifier,
) {
    val itemWidth = 108.dp
    val itemHeight = 46.dp
    val density = LocalDensity.current
    val itemWidthPx = with(density) { itemWidth.toPx() }

    Surface(
        modifier = modifier,
        shape = CircleShape,
        color = MaterialTheme.colorScheme.surfaceContainerHighest,
        shadowElevation = 10.dp,
        tonalElevation = 4.dp,
    ) {
        Box(
            modifier = Modifier.padding(6.dp),
        ) {
            // GPU-accelerated sliding pill indicator that tracks pager swipe & predictive back 1:1
            Box(
                modifier = Modifier
                    .width(itemWidth)
                    .height(itemHeight)
                    .graphicsLayer {
                        val pos = (pagerState.currentPage + pagerState.currentPageOffsetFraction) *
                            (1f - backToStartProgress)
                        translationX = pos * itemWidthPx
                    }
                    .clip(CircleShape)
                    .background(MaterialTheme.colorScheme.primaryContainer),
            )

            Row(
                horizontalArrangement = Arrangement.Start,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                tabs.forEachIndexed { index, tab ->
                    val selected = pagerState.currentPage == index
                    val fgColor by animateColorAsState(
                        targetValue = if (selected) MaterialTheme.colorScheme.onPrimaryContainer
                        else MaterialTheme.colorScheme.onSurfaceVariant,
                        animationSpec = tween(durationMillis = 120),
                        label = "navFg",
                    )
                    Box(
                        modifier = Modifier
                            .width(itemWidth)
                            .height(itemHeight)
                            .clip(CircleShape)
                            .clickable(
                                interactionSource = remember { MutableInteractionSource() },
                                indication = null,
                                onClick = { onSelect(index) },
                            ),
                        contentAlignment = Alignment.Center,
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.Center,
                        ) {
                            Icon(
                                imageVector = tab.icon,
                                contentDescription = tab.label,
                                tint = fgColor,
                                modifier = Modifier.size(20.dp),
                            )
                            Spacer(Modifier.width(6.dp))
                            Text(
                                text = tab.label,
                                color = fgColor,
                                style = MaterialTheme.typography.labelLarge,
                                maxLines = 1,
                            )
                        }
                    }
                }
            }
        }
    }
}
