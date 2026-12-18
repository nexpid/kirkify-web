# Kirkify Android (On-Device)

Nativní Android aplikace (**Kotlin + Jetpack Compose + Material 3**) pro **100% lokální (on-device)** Kirkify fotek i videí bez nutnosti PC serveru.

## Funkce

- **On-device AI Engine (čistý Kotlin + ONNX Runtime):**
  - Detekce: `det_500m.onnx` (`buffalo_s`, ~2,5 MB)
  - Identity embedding: `w600k_mbf.onnx` (`buffalo_s`, ~13,6 MB)
  - Face swap: `inswapper_128_fp16.onnx` (~264 MB) + přibalená `inswapper_emap.bin` matice (1 MB)
  - Volitelný HD enhancer: `gfpgan_1.4_fp16.onnx` (~162 MB)
  - Podpora výběru akcelerátoru: **Auto / XNNPACK (ARM64) / NNAPI / QNN (Snapdragon NPU) / CPU**
- **HW Video Pipeline:** nativní `MediaExtractor` → HW `MediaCodec` dekodér → swap → HW `MediaCodec` H.264 enkodér → `MediaMuxer` (zachovává původní audio stopu) běžící v **`ForegroundService`** s notifikací a progress barem.
- **Bubbly Material 3 UI:**
  - Výchozí akcent **`#4a36dd`** + volitelný **Dynamic Color (Material You)** + přepínač **Systém / Tmavý / Světlý**.
  - Interaktivní **průsvitné zaoblené obdélníky** nad detekovanými obličeji, **Znovu** & **Preview** tlačítka, video scrubber, **Rychlá / HD / Ultra HD** presety + rozbalovací *Pokročilé nastavení*.
  - Stabilní živý náhled při renderu videa (poslední snímek zůstává zobrazený, dokud nepřijde další).
  - Přibalené výchozí fotky `assets/kirks/` + vlastní fotky v interní paměti appky s průměrováním embeddingů.
  - Automatické ukládání výsledků do Galerie (`Pictures/Kirkify`, `Movies/Kirkify`) + systémové tlačítko **Sdílet**.

## Build (Android Studio nebo CLI)

Vyžaduje JDK 17+ a Android SDK (`android-36`).

```bash
cd android
./gradlew assembleDebug
```

Hotové APK vznikne v `android/app/build/outputs/apk/debug/app-debug.apk`.
Při prvním spuštění otevři záložku **HW & Modely** a klepni na **Stáhnout vše**.
