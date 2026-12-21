package xyz.nexpid.kirkify.data

import android.content.Context
import android.os.Build
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import xyz.nexpid.kirkify.engine.AiBackend
import xyz.nexpid.kirkify.engine.QualityPreset
import xyz.nexpid.kirkify.engine.isMediaTek
import xyz.nexpid.kirkify.ui.theme.ThemeMode
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.onEach

private val Context.dataStore by preferencesDataStore(name = "kirkify_settings")

data class AppSettings(
    val themeMode: ThemeMode = ThemeMode.SYSTEM,
    val dynamicColor: Boolean = false,
    val aiBackend: AiBackend = AiBackend.AUTO,
    val qualityPreset: QualityPreset = QualityPreset.HD,
    val useEnhancer: Boolean = true,
    val enhancerBlend: Float = 0.80f,
    val maskFeather: Float = 0.15f,
    val colorMatch: Boolean = true,
    val detSize: Int = 640,
    val detThresh: Float = 0.50f,
    val turboVideo: Boolean = false,
    val frameStep: Int = 1,
    val videoBitrateMbps: Int = 10,
    val similarityThresh: Float = 0.36f,
) {
    // The video override must never overwrite the user's photo/HD settings.
    fun forMedia(isVideo: Boolean): AppSettings = when {
        !isVideo -> copy(turboVideo = false)
        turboVideo -> copy(useEnhancer = false, detSize = detSize.coerceAtMost(320))
        else -> this
    }
}

class SettingsStore(private val context: Context) {
    private val defaultTurbo = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        isMediaTek(Build.SOC_MANUFACTURER, Build.SOC_MODEL, Build.HARDWARE)
    } else {
        isMediaTek("", "", Build.HARDWARE)
    }

    private val themePrefs = context.getSharedPreferences("kirkify_theme_cache", Context.MODE_PRIVATE)

    private object Keys {
        val THEME = stringPreferencesKey("theme_mode")
        val DYNAMIC = booleanPreferencesKey("dynamic_color")
        val AI_BACKEND = stringPreferencesKey("ai_backend")
        val PRESET = stringPreferencesKey("quality_preset")
        val USE_ENH = booleanPreferencesKey("use_enhancer")
        val ENH_BLEND = floatPreferencesKey("enhancer_blend")
        val FEATHER = floatPreferencesKey("mask_feather")
        val COLOR_MATCH = booleanPreferencesKey("color_match")
        val DET_SIZE = intPreferencesKey("det_size")
        val DET_THRESH = floatPreferencesKey("det_thresh")
        val TURBO_VIDEO = booleanPreferencesKey("turbo_video")
        val FRAME_STEP = intPreferencesKey("frame_step")
        val BITRATE = intPreferencesKey("video_bitrate_mbps")
        val SIM_THRESH = floatPreferencesKey("similarity_thresh")
    }

    /** Fast synchronous initial theme read to avoid Material You color flash on cold start. */
    val initialSettings: AppSettings
        get() {
            val cachedTheme = runCatching {
                ThemeMode.valueOf(themePrefs.getString("theme_mode", ThemeMode.SYSTEM.name) ?: ThemeMode.SYSTEM.name)
            }.getOrDefault(ThemeMode.SYSTEM)
            val cachedDynamic = themePrefs.getBoolean("dynamic_color", false)
            return AppSettings(
                themeMode = cachedTheme,
                turboVideo = defaultTurbo,
                dynamicColor = cachedDynamic,
            )
        }

    private fun cacheTheme(themeMode: ThemeMode, dynamicColor: Boolean) {
        themePrefs.edit()
            .putString("theme_mode", themeMode.name)
            .putBoolean("dynamic_color", dynamicColor)
            .apply()
    }

    val settings: Flow<AppSettings> = context.dataStore.data.map { p ->
        AppSettings(
            themeMode = runCatching { ThemeMode.valueOf(p[Keys.THEME] ?: "SYSTEM") }.getOrDefault(ThemeMode.SYSTEM),
            dynamicColor = p[Keys.DYNAMIC] ?: false,
            aiBackend = runCatching { AiBackend.valueOf(p[Keys.AI_BACKEND] ?: "AUTO") }.getOrDefault(AiBackend.AUTO),
            qualityPreset = runCatching { QualityPreset.valueOf(p[Keys.PRESET] ?: "HD") }.getOrDefault(QualityPreset.HD),
            useEnhancer = p[Keys.USE_ENH] ?: true,
            enhancerBlend = p[Keys.ENH_BLEND] ?: 0.80f,
            maskFeather = p[Keys.FEATHER] ?: 0.15f,
            colorMatch = p[Keys.COLOR_MATCH] ?: true,
            detSize = p[Keys.DET_SIZE] ?: 640,
            detThresh = p[Keys.DET_THRESH] ?: 0.50f,
            turboVideo = p[Keys.TURBO_VIDEO] ?: defaultTurbo,
            frameStep = p[Keys.FRAME_STEP] ?: 1,
            videoBitrateMbps = p[Keys.BITRATE] ?: 10,
            similarityThresh = p[Keys.SIM_THRESH] ?: 0.36f,
        )
    }.onEach { s ->
        cacheTheme(s.themeMode, s.dynamicColor)
    }

    suspend fun update(transform: (AppSettings) -> AppSettings) {
        context.dataStore.edit { prefs ->
            val current = AppSettings(
                themeMode = runCatching { ThemeMode.valueOf(prefs[Keys.THEME] ?: "SYSTEM") }.getOrDefault(ThemeMode.SYSTEM),
                dynamicColor = prefs[Keys.DYNAMIC] ?: false,
                aiBackend = runCatching { AiBackend.valueOf(prefs[Keys.AI_BACKEND] ?: "AUTO") }.getOrDefault(AiBackend.AUTO),
                qualityPreset = runCatching { QualityPreset.valueOf(prefs[Keys.PRESET] ?: "HD") }.getOrDefault(QualityPreset.HD),
                useEnhancer = prefs[Keys.USE_ENH] ?: true,
                enhancerBlend = prefs[Keys.ENH_BLEND] ?: 0.80f,
                maskFeather = prefs[Keys.FEATHER] ?: 0.15f,
                colorMatch = prefs[Keys.COLOR_MATCH] ?: true,
                detSize = prefs[Keys.DET_SIZE] ?: 640,
                detThresh = prefs[Keys.DET_THRESH] ?: 0.50f,
                turboVideo = prefs[Keys.TURBO_VIDEO] ?: defaultTurbo,
                frameStep = prefs[Keys.FRAME_STEP] ?: 1,
                videoBitrateMbps = prefs[Keys.BITRATE] ?: 10,
                similarityThresh = prefs[Keys.SIM_THRESH] ?: 0.36f,
            )
            val next = transform(current)
            prefs[Keys.THEME] = next.themeMode.name
            prefs[Keys.DYNAMIC] = next.dynamicColor
            prefs[Keys.AI_BACKEND] = next.aiBackend.name
            prefs[Keys.PRESET] = next.qualityPreset.name
            prefs[Keys.USE_ENH] = next.useEnhancer
            prefs[Keys.ENH_BLEND] = next.enhancerBlend
            prefs[Keys.FEATHER] = next.maskFeather
            prefs[Keys.COLOR_MATCH] = next.colorMatch
            prefs[Keys.DET_SIZE] = next.detSize
            prefs[Keys.DET_THRESH] = next.detThresh
            prefs[Keys.TURBO_VIDEO] = next.turboVideo
            prefs[Keys.FRAME_STEP] = next.frameStep
            prefs[Keys.BITRATE] = next.videoBitrateMbps
            prefs[Keys.SIM_THRESH] = next.similarityThresh
            cacheTheme(next.themeMode, next.dynamicColor)
        }
    }
}
