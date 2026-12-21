# Kirkify Android (On-Device)

Nativní Android aplikace (**Kotlin + Jetpack Compose + Material 3 Expressive**) pro **100% lokální (on-device)** Kirkify fotek i videí bez nutnosti PC serveru.

## Kirkify Android 0.4.0 (versionCode 40)

V režimu **Auto** aplikace při prvním zpracování videa porovná výkon INSwapperu na CPU, XNNPACK a dostupných variantách WebGPU. Na třech přibalených snímcích ověří každý výřez proti CPU v FP32 s minimálním SSIM 0,96. V záložce **Modely** můžeš měření opakovat přes **Porovnat rychlost**. NNAPI se zkouší pouze v ruční diagnostice. Test může trvat několik minut a vytvořit místní kopii FP16 o velikosti 265 MiB.

- **Odolnější modely a export:** stažené modely se ověřují podle velikosti a SHA-256. Video export hlídá timeout kodeků a platný MP4; při neúspěšném uložení do galerie zůstane výsledek dostupný ke sdílení.
- **Méně režie při zpracování:** opakovaně se používají výstupní buffery detektoru, přeskočí se kopírování úrovní bez kandidátů a YUV převod pracuje s výřezem dekodéru a průměruje chroma přes celé bloky 2×2.

- **Okamžitá detekce při výběru fotky/videa:** načte se pouze detektor `det_500m.onnx` (~2,5 MB) bez předčasného načítání `inswapper_128.onnx` a `w600k_r50.onnx`. Identita cílové osoby ve videu se počítá až těsně před exportem.
- **Rychlý náhled a export fotek:** Studio a Knihovna sdílejí mezipaměť miniatur, export fotky znovu využije již detekované obličeje i nezměněný náhled (`PhotoRenderCache`), GFPGAN FP16 převody běží přes předpočítanou 64K tabulku (`EnhancerChannels`) a PNG se komprimuje pouze jednou pro sdílení i Galerii.
- **Video v plném rozlišení** používá každý snímek, měkkou masku a barevné sladění. Nastavení původního režimu Turbo a vynechávání snímků se už nepoužívají. GFPGAN má vlastní přepínač a vyžaduje stažení volitelného modelu.

Po dokončení exportu zobrazuje Studio průměr a p95 jednotlivých fází. Přes **Sdílet profil výkonu** lze uložit CSV bez obrázků. Podrobnosti o metodice a dřívějších měřeních najdeš v [protokolu](PERFORMANCE.md). Pro porovnání dvou exportů stejného klipu, zdrojové tváře a nastavení použij v adresáři `android` příkaz níže. Kontrola videí vyžaduje Python s NumPy, OpenCV, ONNX Runtime a program ffprobe.

```bash
python compare_exports.py pred.csv po.csv --videos pred.mp4 po.mp4
```

## Funkce

- **On-device AI Engine (Kotlin + Java + ONNX Runtime):**
  - Detekce: `det_500m.onnx` (`buffalo_s`, ~2,5 MB)
  - Identity embedding: `w600k_r50.onnx` (`buffalo_l`, ~167 MB)
  - Face swap: `inswapper_128.onnx` (~529 MB) + přibalená `inswapper_emap.bin` matice (1 MB)
  - Volitelný HD enhancer: `gfpgan_1.4_fp16.onnx` (~162 MB)
  - Podpora výběru akcelerátoru: **Auto / WebGPU / XNNPACK / CPU** pro video. QNN je dostupné pro fotky podle zařízení.
- **3-fázová HW Video Pipeline:** paralelní `MediaExtractor` + HW `MediaCodec` dekodér → ONNX swap → HW `MediaCodec` H.264 enkodér + `MediaMuxer` (zachovává původní audio stopu) s dynamicky omezeným `FramePool` v **`ForegroundService`** s `WakeLock`, notifikací a živým náhledem.
- **Material 3 Expressive UI:**
  - Výchozí akcent **`#4a36dd`** + **Dynamic Color (Material You)** + **Systém / Tmavý / Světlý** + kruhová iris reveal animace při startu.
  - Interaktivní průsvitné zaoblené obdélníky nad detekovanými obličeji, **Znovu** & **Preview** tlačítka, video scrubber, **Rychlá / HD / Ultra HD** presety + **HD vylepšení** + M3 `ModalBottomSheet` *Pokročilé nastavení*.
  - Přibalené výchozí fotky `assets/kirks/` + vlastní fotky s diskovou cache embeddingů a průměrováním identit.
  - Automatické ukládání výsledků do Galerie (`Pictures/Kirkify`, `Movies/Kirkify`) + systémové **Sdílet**.

## Build (Android Studio nebo CLI)

Vyžaduje JDK 17+ a Android SDK (`android-36`).

```bash
cd android
./gradlew :app:testReleaseUnitTest :app:assembleRelease
```

Hotové split APK pro jednotlivé architektury (`arm64-v8a`, `armeabi-v7a`, `x86_64`, `x86`) i univerzální APK (`app-universal-release.apk`) vzniknou v `android/app/build/outputs/apk/release/`.
Při prvním spuštění otevři záložku **Modely** a klepni na **Stáhnout vše** (pro běžný swap bez HD stačí 3 povinné modely ~700 MB).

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
