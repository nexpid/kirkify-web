# Kirkify Android (On-Device)

Nativní Android aplikace (**Kotlin + Jetpack Compose + Material 3 Expressive**) pro **100% lokální (on-device)** Kirkify fotek i videí bez nutnosti PC serveru.

## Turbo pro video (automatické na MediaTeku, volitelné všude)

Režim **Turbo pro video** výrazně zrychluje zpracování videí při zachování všech ostatních režimů (**Rychlá**, **HD**, **Ultra HD**) i zpracování fotek v plné kvalitě:

1. Na rozpoznaných čipech **MediaTek / Dimensity** (`mt6*`, `mt8*`) je **Turbo pro video** ve výchozím stavu zapnuté. Na ostatních čipech (Google Tensor, Qualcomm Snapdragon, Samsung Exynos aj.) ho můžeš kdykoliv zapnout přepínačem v kartě **Kvalita & Render** nebo v **Pokročilém nastavení**.
2. Turbo nepřebíjí tvoje nastavení pro fotky — u fotek se vždy použije vybraný preset (**Rychlá / HD / Ultra HD**) včetně GFPGAN.
3. Výběrem **Rychlá**, **HD** nebo **Ultra HD** při otevřeném videu se Turbo vypne (a přepínačem ho lze kdykoliv znovu zapnout).
4. **Co Turbo dělá:** vypne GFPGAN pro video, zmenší delší stranu detektoru na max 320 px s obdélníkovým zarovnáním na násobek 32 (bez zbytečných černých okrajů), skládá výřez přes hardwarově filtrovaný `Canvas` a u jednoho stabilního obličeje může znovu použít výstup `inswapper_128` nejvýše pro další 2 snímky do 90 ms (s kontrolou posunu i lokálních 16×16 bloků např. pro pohyb úst; barevné sladění a zarovnání na aktuální landmarky běží na každém snímku).

Průběh exportu videa zobrazuje aktivní AI backend, HW enkodér, celkové FPS i průměrné časy jednotlivých fází AI na snímek (`Detekce • Výměna • HD` + počet opakovaně použitých výřezů).

## Funkce

- **On-device AI Engine (čistý Kotlin + ONNX Runtime):**
  - Detekce: `det_500m.onnx` (`buffalo_s`, ~2,5 MB)
  - Identity embedding: `w600k_r50.onnx` (`buffalo_l`, ~167 MB)
  - Face swap: `inswapper_128.onnx` (~529 MB) + přibalená `inswapper_emap.bin` matice (1 MB)
  - Volitelný HD enhancer: `gfpgan_1.4_fp16.onnx` (~162 MB)
  - Podpora výběru akcelerátoru: **Auto / GPU (WebGPU přes Vulkan) / NNAPI (FP16) / XNNPACK (ARM64 CPU) / QNN (Snapdragon NPU) / CPU**
- **3-fázová HW Video Pipeline:** paralelní `MediaExtractor` + HW `MediaCodec` dekodér → ONNX swap → HW `MediaCodec` H.264 enkodér + `MediaMuxer` (zachovává původní audio stopu) v **`ForegroundService`** s `WakeLock`, notifikací a živým náhledem.
- **Material 3 Expressive UI:**
  - Výchozí akcent **`#4a36dd`** + **Dynamic Color (Material You)** + **Systém / Tmavý / Světlý** + kruhová iris reveal animace při startu.
  - Interaktivní průsvitné zaoblené obdélníky nad detekovanými obličeji, **Znovu** & **Preview** tlačítka, video scrubber, **Rychlá / HD / Ultra HD** presety + **Turbo pro video** + M3 `ModalBottomSheet` *Pokročilé nastavení*.
  - Přibalené výchozí fotky `assets/kirks/` + vlastní fotky s diskovou cache embeddingů a průměrováním identit.
  - Automatické ukládání výsledků do Galerie (`Pictures/Kirkify`, `Movies/Kirkify`) + systémové **Sdílet**.

## Build (Android Studio nebo CLI)

Vyžaduje JDK 17+ a Android SDK (`android-36`).

```bash
cd android
./gradlew testReleaseUnitTest assembleRelease
```

Hotové split APK vzniknou v `android/app/build/outputs/apk/release/` (`app-arm64-v8a-release.apk` a `app-x86_64-release.apk`).
Při prvním spuštění otevři záložku **Modely** a klepni na **Stáhnout vše** (pro Turbo a běžný swap stačí 3 povinné modely ~700 MB).

### Volitelné samostatné sestavení `Kirkify MTK` (vedle hlavní aplikace)

Pokud chceš nainstalovat separátní balíček `xyz.nexpid.kirkify.mtk` (*Kirkify MTK*) souběžně s hlavní aplikací `xyz.nexpid.kirkify`:

```bash
cd android
./gradlew -PmtkBuild :app:testReleaseUnitTest :app:assembleRelease
```
