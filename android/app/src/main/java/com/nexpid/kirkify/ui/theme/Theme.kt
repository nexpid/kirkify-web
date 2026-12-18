package com.nexpid.kirkify.ui.theme

import android.os.Build
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

val KirkifyAccent = Color(0xFF4A36DD)
val KirkifyAccentLight = Color(0xFF7B6CF6)
val KirkifySuccess = Color(0xFF34D399)
val KirkifyWarning = Color(0xFFFBBF24)
val KirkifyDanger = Color(0xFFFB7185)

private val DarkColorScheme = darkColorScheme(
    primary = Color(0xFF8C7FFF),
    onPrimary = Color(0xFF160B66),
    primaryContainer = Color(0xFF4A36DD),
    onPrimaryContainer = Color(0xFFECE9FF),
    secondary = Color(0xFFA79FFF),
    onSecondary = Color(0xFF1D1559),
    secondaryContainer = Color(0xFF282447),
    onSecondaryContainer = Color(0xFFE0DCFF),
    tertiary = KirkifySuccess,
    background = Color(0xFF0C0E17),
    onBackground = Color(0xFFEEF0FA),
    surface = Color(0xFF141726),
    onSurface = Color(0xFFEEF0FA),
    surfaceVariant = Color(0xFF1E2238),
    onSurfaceVariant = Color(0xFF9EA5C4),
    outline = Color(0xFF353B5B),
    outlineVariant = Color(0xFF252A44),
    error = KirkifyDanger,
)

private val LightColorScheme = lightColorScheme(
    primary = KirkifyAccent,
    onPrimary = Color.White,
    primaryContainer = Color(0xFFE6E2FF),
    onPrimaryContainer = Color(0xFF1A0D75),
    secondary = Color(0xFF5E54B5),
    onSecondary = Color.White,
    secondaryContainer = Color(0xFFEEEBFA),
    onSecondaryContainer = Color(0xFF241D5C),
    tertiary = Color(0xFF10B981),
    background = Color(0xFFF3F3FA),
    onBackground = Color(0xFF16182C),
    surface = Color.White,
    onSurface = Color(0xFF16182C),
    surfaceVariant = Color(0xFFECEAF9),
    onSurfaceVariant = Color(0xFF5D6282),
    outline = Color(0xFFC5C2E2),
    outlineVariant = Color(0xFFE0DDF4),
    error = Color(0xFFE11D48),
)

// Extra-rounded bubbly Material 3 shapes
val KirkifyShapes = Shapes(
    extraSmall = RoundedCornerShape(10.dp),
    small = RoundedCornerShape(14.dp),
    medium = RoundedCornerShape(20.dp),
    large = RoundedCornerShape(24.dp),
    extraLarge = RoundedCornerShape(28.dp),
)

val KirkifyTypography = Typography(
    headlineSmall = TextStyle(
        fontSize = 22.sp,
        fontWeight = FontWeight.ExtraBold,
        letterSpacing = (-0.3).sp,
    ),
    titleLarge = TextStyle(
        fontSize = 19.sp,
        fontWeight = FontWeight.ExtraBold,
        letterSpacing = (-0.2).sp,
    ),
    titleMedium = TextStyle(
        fontSize = 16.sp,
        fontWeight = FontWeight.Bold,
    ),
    titleSmall = TextStyle(
        fontSize = 14.sp,
        fontWeight = FontWeight.Bold,
    ),
    bodyMedium = TextStyle(
        fontSize = 14.sp,
        lineHeight = 20.sp,
    ),
    bodySmall = TextStyle(
        fontSize = 12.sp,
        lineHeight = 16.sp,
    ),
    labelLarge = TextStyle(
        fontSize = 14.sp,
        fontWeight = FontWeight.Bold,
    ),
    labelMedium = TextStyle(
        fontSize = 12.sp,
        fontWeight = FontWeight.SemiBold,
    ),
)

enum class ThemeMode { SYSTEM, DARK, LIGHT }

@Composable
fun KirkifyTheme(
    themeMode: ThemeMode = ThemeMode.SYSTEM,
    dynamicColor: Boolean = false,
    content: @Composable () -> Unit,
) {
    val darkTheme = when (themeMode) {
        ThemeMode.SYSTEM -> isSystemInDarkTheme()
        ThemeMode.DARK -> true
        ThemeMode.LIGHT -> false
    }

    val colorScheme = when {
        dynamicColor && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S -> {
            val ctx = LocalContext.current
            if (darkTheme) dynamicDarkColorScheme(ctx) else dynamicLightColorScheme(ctx)
        }
        darkTheme -> DarkColorScheme
        else -> LightColorScheme
    }

    MaterialTheme(
        colorScheme = colorScheme,
        typography = KirkifyTypography,
        shapes = KirkifyShapes,
        content = content,
    )
}
