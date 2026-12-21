package xyz.nexpid.kirkify.ui.components

import android.graphics.Bitmap
import androidx.compose.runtime.Composable
import androidx.compose.runtime.State
import androidx.compose.runtime.key
import androidx.compose.runtime.produceState
import androidx.compose.ui.platform.LocalContext
import xyz.nexpid.kirkify.data.SourceFaceItem
import xyz.nexpid.kirkify.data.ThumbnailCache
import xyz.nexpid.kirkify.data.loadThumbnail

@Composable
internal fun sourceThumbnail(item: SourceFaceItem): State<Bitmap?> = key(item.id) {
    val context = LocalContext.current
    produceState(ThumbnailCache.get(item.id), item.id) {
        if (value == null) value = loadThumbnail(context, item)
    }
}
