package xyz.nexpid.kirkify.ui.theme

import android.os.Build
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.MaterialExpressiveTheme
import androidx.compose.material3.MotionScheme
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
val KirkifySuccess = Color(0xFF34D399)
val KirkifyDanger = Color(0xFFFB7185)

private val DarkColorScheme = darkColorScheme(
    primary = Color(0xFFBDB4FF),
    onPrimary = Color(0xFF200C8F),
    primaryContainer = Color(0xFF4A36DD),
    onPrimaryContainer = Color(0xFFECE9FF),
    secondary = Color(0xFFC4BFFF),
    onSecondary = Color(0xFF282061),
    secondaryContainer = Color(0xFF2B2848),
    onSecondaryContainer = Color(0xFFE4E0FF),
    tertiary = KirkifySuccess,
    onTertiary = Color(0xFF003824),
    background = Color(0xFF0D0E15),
    onBackground = Color(0xFFE9EAF4),
    surface = Color(0xFF0D0E15),
    onSurface = Color(0xFFE9EAF4),
    surfaceContainerLowest = Color(0xFF08090E),
    surfaceContainerLow = Color(0xFF141621),
    surfaceContainer = Color(0xFF191C2A),
    surfaceContainerHigh = Color(0xFF222538),
    surfaceContainerHighest = Color(0xFF2C3047),
    surfaceVariant = Color(0xFF222538),
    onSurfaceVariant = Color(0xFFB4B7CF),
    outline = Color(0xFF474C6B),
    outlineVariant = Color(0xFF2A2E46),
    error = KirkifyDanger,
)

private val LightColorScheme = lightColorScheme(
    primary = KirkifyAccent,
    onPrimary = Color.White,
    primaryContainer = Color(0xFFE4DFFF),
    onPrimaryContainer = Color(0xFF14056D),
    secondary = Color(0xFF5A529B),
    onSecondary = Color.White,
    secondaryContainer = Color(0xFFE7E4FA),
    onSecondaryContainer = Color(0xFF1F1856),
    tertiary = Color(0xFF0E9F6E),
    onTertiary = Color.White,
    background = Color(0xFFF6F5FC),
    onBackground = Color(0xFF171824),
    surface = Color(0xFFF6F5FC),
    onSurface = Color(0xFF171824),
    surfaceContainerLowest = Color.White,
    surfaceContainerLow = Color(0xFFF0EFFA),
    surfaceContainer = Color(0xFFEAE8F6),
    surfaceContainerHigh = Color(0xFFE2E0F0),
    surfaceContainerHighest = Color(0xFFDAD7E8),
    surfaceVariant = Color(0xFFE2E0F0),
    onSurfaceVariant = Color(0xFF565973),
    outline = Color(0xFF7B7F9E),
    outlineVariant = Color(0xFFC8C6DC),
    error = Color(0xFFDC2626),
)

// Material 3 Expressive generous rounded scale
val KirkifyShapes = Shapes(
    extraSmall = RoundedCornerShape(10.dp),
    small = RoundedCornerShape(14.dp),
    medium = RoundedCornerShape(20.dp),
    large = RoundedCornerShape(26.dp),
    extraLarge = RoundedCornerShape(32.dp),
)

val KirkifyTypography = Typography(
    headlineMedium = TextStyle(
        fontSize = 26.sp,
        fontWeight = FontWeight.ExtraBold,
        letterSpacing = (-0.5).sp,
    ),
    headlineSmall = TextStyle(
        fontSize = 22.sp,
        fontWeight = FontWeight.ExtraBold,
        letterSpacing = (-0.3).sp,
    ),
    titleLarge = TextStyle(
        fontSize = 20.sp,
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

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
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

    MaterialExpressiveTheme(
        colorScheme = colorScheme,
        motionScheme = MotionScheme.expressive(),
        typography = KirkifyTypography,
        shapes = KirkifyShapes,
        content = content,
    )
}
