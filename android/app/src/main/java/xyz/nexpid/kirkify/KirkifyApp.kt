package xyz.nexpid.kirkify

import android.app.Application
import xyz.nexpid.kirkify.data.ModelManager
import xyz.nexpid.kirkify.data.SettingsStore
import xyz.nexpid.kirkify.data.SourceFaceRepository
import xyz.nexpid.kirkify.engine.OnnxFaceEngine

class KirkifyApp : Application() {
    lateinit var settingsStore: SettingsStore
        private set
    lateinit var modelManager: ModelManager
        private set
    lateinit var faceEngine: OnnxFaceEngine
        private set
    lateinit var sourceFaceRepo: SourceFaceRepository
        private set

    override fun onCreate() {
        super.onCreate()
        settingsStore = SettingsStore(this)
        modelManager = ModelManager(this)
        faceEngine = OnnxFaceEngine(this, modelManager)
        sourceFaceRepo = SourceFaceRepository(this, faceEngine)
    }
}
