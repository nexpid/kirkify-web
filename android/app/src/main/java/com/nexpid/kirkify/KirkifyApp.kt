package com.nexpid.kirkify

import android.app.Application
import com.nexpid.kirkify.data.ModelManager
import com.nexpid.kirkify.data.SettingsStore
import com.nexpid.kirkify.data.SourceFaceRepository
import com.nexpid.kirkify.engine.OnnxFaceEngine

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
