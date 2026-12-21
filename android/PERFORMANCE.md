# Kirkify Android 0.3.5 a 0.3.6 – výsledky měření

## Před změnami výkonu

| Fáze | Průměr v ms | p95 v ms |
|---|---:|---:|
| Dekódování videa | neměřeno | neměřeno |
| Příprava detektoru z RGB | 5,717 | 10,898 |
| SCRFD a body | 21,936 | 29,787 |
| Zarovnání a vstup | 0,872 | 1,273 |
| INSwapper | 3 166,954 | 3 218,700 |
| GFPGAN se zarovnáním a vložením | 4 486,682 | 5 266,199 |
| Barvy, maska a vložení INSwapperu | 41,114 | 69,968 |
| Enkodér a muxování | neměřeno | neměřeno |

**Měřeno na počítači, bez Androidu.** ONNX Runtime 1.32.0, CPU EP, 2 vlákna na session, OpenCV 5.1.0 s 1 vláknem, limit prostředí 2 CPU. Výchozí propustnost bez kodeků je 0,309 snímku/s bez HD a 0,129 s HD. Samotný INSwapper tvoří 97,8 % času bez HD. Se zapnutým HD tvoří největší část GFPGAN, přibližně 58 %. Přesnou příčinu 0,3 FPS na konkrétním telefonu lze určit až podle jeho CSV, skutečného rozdělení výpočtů a nastavení. Při shodném čísle mohou být příčiny různé.

Test zpracoval samostatné obrázky kirk_0, kirk_5 a kirk_7 v původních velikostech 768 × 1024, 1080 × 1440 a 1200 × 1200. Před měřením provedl jeden zahřívací průchod. Při třech vzorcích je p95 metodou nejbližšího vyššího pořadí rovno maximu. Zdroj kirk_1 byl vypočten jednou na variantu. Byla zpracována detekce s nejvyšším skóre. Běhy začínají v RGB, zahrnují bilineární transformace, sladění barev podle průměru a směrodatné odchylky, měkké okraje a volitelné HD s intenzitou 80 %. Použitá implementace OpenCV je samostatný srovnávací test. Časy ani výstup pixelů se nemusí shodovat s Android Canvas, MediaCodec či nativním GPU.

## Kontrolované kroky

Každá buňka fáze uvádí průměr / p95 v ms. Sloupec FPS udává počet snímků za sekundu sekvenčního výpočtu bez I/O, nejprve bez HD a potom s HD. Časy dekodéru, převodu YUV, enkodéru a muxeru na telefonu zatím nejsou změřené v žádné variantě.

| Běh | RGB a resize | Detekce | Warp a vstup | INSwapper | HD | Barva a vložení | FPS bez / s HD |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 kontrola FP32 | 3,85 / 4,38 | 21,49 / 23,98 | 2,31 / 4,64 | 3235,88 / 3543,23 | 4649,61 / 5767,45 | 31,64 / 42,50 | 0,303 / 0,126 |
| A1 pevné vstupy a výstup ORT | 2,90 / 3,15 | 22,30 / 28,42 | 1,01 / 1,28 | 3094,67 / 3199,44 | 3954,78 / 4648,26 | 35,40 / 53,45 | 0,317 / 0,141 |
| A2 navíc vypnuté aktivní čekání | 2,78 / 3,07 | 16,14 / 21,15 | 0,78 / 0,89 | 2650,75 / 2935,46 | 3426,47 / 3818,18 | 39,39 / 54,84 | 0,369 / 0,163 |
| B0 nová kontrola FP32 | 2,97 / 4,38 | 15,13 / 15,80 | 0,69 / 0,81 | 2503,83 / 2819,62 | 3492,63 / 3654,34 | 31,72 / 46,68 | 0,391 / 0,165 |
| B1 graf FP16, CPU EP | 2,36 / 2,79 | 14,87 / 20,30 | 0,78 / 1,26 | 2374,64 / 2468,73 | 3534,36 / 4119,88 | 20,53 / 25,76 | 0,414 / 0,168 |

A1 a A2 mají ve všech třech případech na výřezu, po vložení i po HD SSIM 1,0 a PSNR +∞ proti A0. B0 je samostatná kontrola bez aktivního čekání. Srovnávej B1 s B0. Rozptyl mezi běhy a pouhé tři snímky neumožňují připsat celý rozdíl jedné změně. Na CPU může ORT provádět operace grafu FP16 v FP32. V profilu přibylo 39 převodů Cast. Skutečná rychlost WebGPU se z toho nedá odvodit.

| B1 proti B0 | Výřez 128 px, SSIM / PSNR dB | Celý snímek, SSIM / PSNR dB | Celý snímek po HD, SSIM / PSNR dB |
|---|---:|---:|---:|
| kirk_0 | 0,999900 / 64,769 | 0,999951 / 69,989 | 0,999645 / 62,757 |
| kirk_5 | 0,999915 / 63,129 | 0,999935 / 68,526 | 0,999769 / 64,396 |
| kirk_7 | 0,999916 / 63,487 | 0,999950 / 69,850 | 0,999779 / 64,694 |

CPU reference používá FP32 INSwapper, stejný dodávaný GFPGAN s vahami FP16 a FP32 vstupy i výstupy na obou stranách. Nejde o referenci s původními FP32 vahami GFPGAN. SSIM na počítači používá RGB, Gaussovo okno 11 × 11 se sigma 1,5, rozsah 255. Údaje z výřezů omezují vliv pozadí na celkové skóre. Neproběhlo vizuální hodnocení časové stability ani hran masky na cílovém zařízení.

## Přesný inventář modelů

Všechny grafy používají IR 6 a doménu ai.onnx. Čísla uzlů jsou před optimalizací ORT. V žádném z generativních modelů nebylo použito INT8.

| Soubor | Opset | Uzly | Vstupy | Výstupy | Inicializátory |
|---|---:|---:|---|---|---|
| det_500m.onnx | 11 | 146 | input.1 FP32 [1,3,H,W] | 9 FP32 výstupů níže | 119 FP32, 7 INT64 |
| w600k_r50.onnx | 11 | 130 | input.1 FP32 [N,3,112,112], symbol N je v souboru zapsán jako None | 683 FP32 [1,512] | 237 FP32 |
| inswapper_128.onnx | 11 | 238 | target FP32 [1,3,128,128], source FP32 [1,512] | output FP32 [1,3,128,128] | 70 FP32, 6 INT64 |
| inswapper_fp16.onnx (lokální kopie) | 11 | 241 | target FP32 [1,3,128,128], source FP32 [1,512] | output FP32 [1,3,128,128] | 68 FP16, 2 FP32, 6 INT64 |
| gfpgan_1.4_fp16.onnx | 15 | 1016 | input FP32 [1,3,512,512] | output FP32 [1,3,512,512] | 238 FP16 |

SCRFD deklaruje skóre 443 [12800,1], 468 [3200,1], 493 [800,1], obdélníky 446 [12800,4], 471 [3200,4], 496 [800,4] a body 449 [12800,10], 474 [3200,10], 499 [800,10]. Deklarované počty platí pro čtverec 640 × 640. Skutečný počet při obdélníkovém vstupu je 2 × (H / krok) × (W / krok) pro kroky 8, 16 a 32.

Volitelná kopie inswapper_fp16.onnx zachovává vstupy i výstup FP32. Aplikace převádí váhy po blocích ze známého souboru a při vytvoření ověří všech 277 668 702 bajtů přes SHA-256. Java převodník byl spuštěn na celém skutečném modelu a soubor ověřen proti offline převodu příkazem cmp. Do repozitáře se nepřidávají váhy. Původní FP32 soubor zůstává beze změny. Volné místo pro vytvoření kopie musí pokrýt model a 64 MiB rezervu. Kopie v cache může být systémem uvolněna.

## Co skutečně poskytuje ORT pro Android

ARM64 knihovna libonnxruntime.so v dodaném APK 0.3.0, AAR 1.32.0 a sestavení 0.3.5 má stejný SHA-256 `cdb41e8b7d0e3cb5e000c705e9904979c3b11de6e4614d2e4398e04ae8dcb1bb`. Kontrolovány byly hlavičky, dynamické symboly, řetězce knihovny a javap nad classes.jar.

- Java nabízí `OrtEnvironment.getAvailableProviders()`, `getEpDevices()`, registraci knihovny EP, `SessionOptions.addWebGPU(Map)`, `addXnnpack(Map)`, `addNnapi(EnumSet)`, `addCPU(boolean)`, `addQnn(Map)`, `addExecutionProvider(List,Map)`, `enableProfiling`, `OrtSession.endProfiling` a `run(inputs,pinnedOutputs)`. Metoda nebo položka enum sama nepotvrzuje funkční EP.
- Exportované symboly C zahrnují `OrtGetApiBase`, `OrtSessionOptionsAppendExecutionProvider_CPU` a `OrtSessionOptionsAppendExecutionProvider_Nnapi`. Obecné připojení EP jde přes tabulku OrtApi. Hlavičky C++ mají `Ort::GetAvailableProviders`, `SessionOptions::AppendExecutionProvider` a C API nabízí `Session_GetEpGraphAssignmentInfo`. JNI používá pro WebGPU a XNNPACK obecné addExecutionProvider.
- V binárce jsou implementace CPU, XNNPACK, WebGPU přes Dawn a NNAPI. Vulkan je cesta Dawn na Androidu. KleidiAI je optimalizace jader MLAS na ARM, není samostatným EP. Přítomnost kódu ani podpora NEON nezaručuje konkrétní jádro pro konkrétní konvoluci. Funkční QNN nebyl prokázán.
- Na počítači profil zaznamenal v FP32 249 vykonaných operací CPU, 0 akcelerovaných a v odvozeném grafu 288 CPU, 0 akcelerovaných. Android vypisuje providery běžící instalace. První běh INSwapperu zaznamená přes ORT profil unikátní ID vykonaných uzlů po optimalizaci. Sloučené podgrafy se mohou jevit jako jedna operace. Profil neodhalí interní plánování ovladače NNAPI. Při chybě profilování aplikace akceleraci v automatickém testu neschválí. Rozložení na Snapdragonu, Tensoru a Dimensity vyžaduje měření přímo na zařízení.
- NNAPI v 0.3.6 zůstává izolované v ruční diagnostice s příznakem CPU_DISABLED. Ani nejlepší čas ho nezařadí do exportu. WebGPU FP16, WebGPU FP32 a XNNPACK musí projít testem proti CPU. Ukládá se ověřená volba pro verzi aplikace, systému, ORT a počet vláken. Při prvním automatickém testu se před voláním ovladače uloží nouzová volba CPU pro případ pádu procesu. Java nedokáže zachytit nativní pád ovladače.
- Rozhraní pro trvalou cache Dawn je `OrtDawnCacheInterface`. Parametr `dawnCacheInterface` přijímá adresu nativní struktury funkcí s životností zařízení. Java mapa neposkytuje souborovou cache. Vlastní nativní callbacky nejsou v těchto APK zapojené. Ukládání volby EP a lokální kopie FP16 neukládá shadery.
- Převod na LiteRT by vyžadoval převod modelu, kontrolu delegace zejména pro Pad, Slice, ReduceMean a Resize a změřené přenosy mezi CPU/GPU. WebGPU API je dostupné, takže bez profilu neúspěšného GPU zatím není důvod aplikaci přepnout na jiný runtime. LiteRT nebylo měřeno.

## Co měří APK

Pro export zůstává sekvenční MediaExtractor → MediaCodec → AI → MediaCodec → MediaMuxer. MediaMetadataRetriever slouží náhledům. Výstup má původní rozlišení po otočení, každý snímek s původním PTS a první kompatibilní zvukovou stopu bez překódování. Nepodporované liché rozměry jsou odmítnuty, aby nedošlo k ořezu. Volbu kodeku provádí Android podle MIME. Zda šlo skutečně o hardware, ověř podle názvu zvoleného kodeku. H.264 je ztrátový.

CSV obsahuje práci dekodéru od předchozího snímku bez čekání na volný bitmapový buffer, YUV a přípravu SCRFD, detekci s body, volitelný výběr identity, zarovnání a přípravu tensorů, samotné volání INSwapperu, čtení výstupu, celé HD, barevné sladění s maskou a vložením a práci enkodéru s muxováním videa. Výstupní paket se páruje podle PTS. Časy kodeků měří práci a čekání volajícího vlákna, ne interní dobu běhu čipu. Kopie zvuku a uzavření MP4 jsou samostatné časy za soubor. Průměr a p95 zahrnují i snímky bez tváře. Fáze běží souběžně, takže součet jejich průměrů se nemusí rovnat převrácené hodnotě FPS.

V 0.3.6 se opakovaně používají přímé buffery i konkrétní vstupní a výstupní tensory INSwapperu. ORT má vypnuté aktivní čekání. Počet vláken se odvozuje z dostupných údajů o kapacitách či frekvencích jader s limitem čtyř, při chybějících údajích nejvýše dvou. Fyzickou afinitu řídí plánovač Androidu. Test volby EP používá tři přibalené fotky a stejný testovací latentní vektor pro všechny varianty. Měří medián tří výměn po zahřátí a požaduje minimální SSIM 0,96 na každém nativním výřezu podle RGB oken 8 × 8. Pro skutečné srovnání celého videa použij postup v README.

Zůstávají alokace zejména pro náhledy, detekované tváře a profilování. Zdrojová identita se připraví před spuštěním videa. Detektor záměrně běží na každém snímku, protože dopad sledování bodů mezi snímky na střihy, překrytí a pohyb nelze ověřit na třech samostatných fotografiích. Nebyla nasazena časová predikce, nová nativní obrazová jádra ani vlastní shader. Pro tyto varianty chybí měření a vizuální ověření proti referenci na telefonu.

## Reprodukce na počítači

Použité verze jsou Python 3.12, ONNX Runtime 1.32.0, ONNX 1.24.0, OpenCV 5.1.0 a NumPy. Do složky models patří čtyři soubory z ModelSpec s původními názvy. Následující příkazy se spouštějí v adresáři android.

```bash
OPENBLAS_NUM_THREADS=1 python measure_stills.py models --compare
python tools/convert_swap.py models/inswapper_128.onnx models/inswapper_fp16.onnx
OPENBLAS_NUM_THREADS=1 python measure_stills.py models --fp16
python tools/make_recipe.py models/inswapper_128.onnx models/inswapper_fp16.onnx > /tmp/inswapper.recipe
cmp /tmp/inswapper.recipe app/src/main/assets/models/inswapper_fp16.recipe
```
