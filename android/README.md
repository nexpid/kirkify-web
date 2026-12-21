# Kirkify Android (On-Device)

Nativní Android aplikace (**Kotlin + Jetpack Compose + Material 3 Expressive**) pro **100% lokální (on-device)** Kirkify fotek i videí bez nutnosti PC serveru.

## Optimalizace (v0.3.4) & Turbo pro video

Aplikace používá stejné optimalizace na všech podporovaných čipech:

- **Měření akcelerace přímo v aplikaci:** v záložce **Modely** můžeš porovnat CPU, XNNPACK, WebGPU a NNAPI na stejném testovacím vstupu. Výběr doporučeného backendu měří jen INSwapper; nezahrnuje detekci, HD ani kodeky, takže konečnou rychlost ověř stejným videem. Test může trvat několik minut.
- **Odolnější modely a export:** stažené modely se ověřují podle velikosti a SHA-256. Video export hlídá timeout kodeků a platný MP4; při neúspěšném uložení do galerie zůstane výsledek dostupný ke sdílení.
- **Méně režie při zpracování:** opakovaně se používají výstupní buffery detektoru, přeskočí se kopírování úrovní bez kandidátů a YUV převod pracuje s výřezem dekodéru a průměruje chroma přes celé bloky 2×2.

- **Okamžitá detekce při výběru fotky/videa:** načte se pouze detektor `det_500m.onnx` (~2,5 MB) bez předčasného načítání `inswapper_128.onnx` a `w600k_r50.onnx`. Identita cílové osoby ve videu se počítá až těsně před exportem.
- **Rychlý náhled a export fotek:** Studio a Knihovna sdílejí mezipaměť miniatur, export fotky znovu využije již detekované obličeje i nezměněný náhled (`PhotoRenderCache`), GFPGAN FP16 převody běží přes předpočítanou 64K tabulku (`EnhancerChannels`) a PNG se komprimuje pouze jednou pro sdílení i Galerii.
- **Turbo pro video:**
  1. Při nové instalaci je **Turbo pro video** ve výchozím stavu zapnuté na všech procesorech (dříve uložená volba má přednost). Přepnout ho můžeš v kartě **Kvalita & Render** nebo v **Pokročilém nastavení**.
  2. Turbo nikdy nemění nastavení pro fotky — u fotek se vždy použije vybraný preset (**Rychlá / HD / Ultra HD**) včetně GFPGAN.
  3. Výběrem **Rychlá**, **HD** nebo **Ultra HD** při otevřeném videu se Turbo vypne.
  4. **Co Turbo dělá:** vypne GFPGAN pro video, zmenší delší stranu detektoru na max 320 px s obdélníkovým zarovnáním na násobek 32 (`ALL_OPT`), skládá výřez přes hardwarově filtrovaný `Canvas` a u jednoho stabilního obličeje může znovu použít výstup `inswapper_128` nejvýše pro další 2 snímky do 90 ms (s kontrolou posunu i lokálních 16×16 bloků např. pro pohyb úst; barevné sladění a zarovnání na aktuální landmarky běží na každém snímku).

Průběh exportu videa zobrazuje aktivní AI backend, HW enkodér, celkové FPS i průměrné časy jednotlivých fází AI na snímek (`Detekce • Výměna • HD` + počet opakovaně použitých výřezů).

## Funkce

- **On-device AI Engine (čistý Kotlin + ONNX Runtime):**
  - Detekce: `det_500m.onnx` (`buffalo_s`, ~2,5 MB)
  - Identity embedding: `w600k_r50.onnx` (`buffalo_l`, ~167 MB)
  - Face swap: `inswapper_128.onnx` (~529 MB) + přibalená `inswapper_emap.bin` matice (1 MB)
  - Volitelný HD enhancer: `gfpgan_1.4_fp16.onnx` (~162 MB)
  - Podpora výběru akcelerátoru: **Auto / GPU (WebGPU přes Vulkan) / NNAPI (FP16) / XNNPACK (CPU) / QNN (Snapdragon NPU) / CPU**
- **3-fázová HW Video Pipeline:** paralelní `MediaExtractor` + HW `MediaCodec` dekodér → ONNX swap → HW `MediaCodec` H.264 enkodér + `MediaMuxer` (zachovává původní audio stopu) s dynamicky omezeným `FramePool` v **`ForegroundService`** s `WakeLock`, notifikací a živým náhledem.
- **Material 3 Expressive UI:**
  - Výchozí akcent **`#4a36dd`** + **Dynamic Color (Material You)** + **Systém / Tmavý / Světlý** + kruhová iris reveal animace při startu.
  - Interaktivní průsvitné zaoblené obdélníky nad detekovanými obličeji, **Znovu** & **Preview** tlačítka, video scrubber, **Rychlá / HD / Ultra HD** presety + **Turbo pro video** + M3 `ModalBottomSheet` *Pokročilé nastavení*.
  - Přibalené výchozí fotky `assets/kirks/` + vlastní fotky s diskovou cache embeddingů a průměrováním identit.
  - Automatické ukládání výsledků do Galerie (`Pictures/Kirkify`, `Movies/Kirkify`) + systémové **Sdílet**.

## Build (Android Studio nebo CLI)

Vyžaduje JDK 17+ a Android SDK (`android-36`).

```bash
cd android
./gradlew :app:testReleaseUnitTest :app:assembleRelease
```

Hotové split APK pro jednotlivé architektury (`arm64-v8a`, `armeabi-v7a`, `x86_64`, `x86`) i univerzální APK (`app-universal-release.apk`) vzniknou v `android/app/build/outputs/apk/release/`.
Při prvním spuštění otevři záložku **Modely** a klepni na **Stáhnout vše** (pro Turbo a běžný swap stačí 3 povinné modely ~700 MB).

### Volitelné samostatné sestavení `Kirkify Fast` (vedle hlavní aplikace)

Pokud chceš nainstalovat separátní balíček `xyz.nexpid.kirkify.mtk` (*Kirkify Fast*, zachovávající kompatibilitu úložiště se sestavením `Kirkify MTK`) souběžně s hlavní aplikací `xyz.nexpid.kirkify`:

```bash
cd android
./gradlew -PmtkBuild :app:testReleaseUnitTest :app:lintRelease :app:assembleRelease
```

### Měření detekce na počítači

Volitelný skript porovnává úrovně optimalizace grafu `BASIC` a `ALL` a obdélníkové zarovnání SCRFD detektoru:

```bash
python benchmark_detector.py /cesta/det_500m.onnx
```
