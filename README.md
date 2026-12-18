# Kirkify Web — HD Face Swap Studio & API

Moderní multiplatformní webový server a REST/WebSocket API inspirovaný [nexpid/intel-kirkify.py](https://github.com/nexpid/intel-kirkify.py), postavený na **FastAPI**, **InsightFace (`buffalo_l` + `inswapper_128`)**, **ONNX HD Face Enhancerech (`GFPGAN 1.4` / `GPEN-BFR-512`)** a rychlé **in-memory FFmpeg HW pipeline** bez dočasných PNG souborů na disku.

## Hlavní funkce

- **HD Kirkify výstup:**
  - Volitelný 512×512 AI Face Enhancer (**GFPGAN 1.4** nebo **GPEN-BFR-512**) běžící přímo přes ONNX Runtime na stejné GPU jako face swapper (bez PyTorche), se sliderem síly (`Blend 0–100 %`).
  - **Průměrování embeddingů (HD Kirk / Multi-photo):** místo náhodného výběru malé fotky lze zprůměrovat embedding z více ostrých fotek pro výrazně věrnější a stabilnější výsledek.
  - Jemné zjemnění okrajů masky (`Mask Feather`) a barevné sladění pleti (`Lab Color Match`).
- **Rychlé zpracování videa (Zero-PNG FFmpeg Streaming):**
  - Snímky se streamují přímo v paměti přes FFmpeg pipy bez ukládání statisíců PNG na disk.
  - Automatická detekce a self-test HW akcelerace FFmpeg pro dekódování (`cuda`, `qsv`, `vaapi`, `d3d11va`) i enkódování (**NVIDIA NVENC**, **Intel QSV**, **Linux VAAPI pro Intel/AMD**, **AMD AMF**, fallback `libx264`/`libx265`).
  - Výstup jako **MP4 (H.264 / H.265)** s přímým kopírováním zvuku, nebo **GIF / animovaný WebP**.
- **Interaktivní webové rozhraní na `0.0.0.0:5475`:**
  - Nahrání cílového obrázku nebo videa s okamžitým **náhledem detekce obličejů** (u videa posuvník času + rychlý **1-Frame HD Preview** se sliderem Před/Po ještě před renderem celého videa).
  - Možnost kliknutím zapnout/vypnout konkrétní osoby (včetně párování identity napříč videem přes cosine similarity).
  - **Knihovna zdrojových obličejů:** přibalené výchozí `kirks/` fotky + nahrání vlastních fotek s detekcí a výběrem konkrétních obličejů.
  - **Fronta úloh (Single-GPU Job Queue)** s živým průběhem, FPS, ETA a náhledem renderovaného snímku přes WebSocket.
  - **Správce AI modelů** přímo v UI (stažení jedním klikem s progress barem) + živá diagnostika hardwaru.
- **Připraveno pro budoucí Docker Compose & Android aplikaci:**
  - Čisté REST API `/api/v1/*` s automatickou OpenAPI dokumentací na `/docs` a WebSocketem `/ws/events`.
  - Volitelná ochrana pomocí `KIRKIFY_API_KEY` (`X-API-Key`, `Authorization: Bearer`, nebo `?api_key=`).
  - Dočasné cílové uploady a výstupy se automaticky mažou při restartu i po vypršení TTL (`KIRKIFY_TEMP_TTL`); v `data/` zůstávají jen modely, knihovna zdrojových obličejů a `config.json`.

---

## Požadavky

1. **[uv](https://docs.astral.sh/uv/)** (správa Pythonu 3.12 a závislostí na Windows i Linuxu)
2. **FFmpeg & FFprobe** dostupné v systémovém `PATH`
   - Linux (Arch/Debian/Ubuntu): `sudo pacman -S ffmpeg` / `sudo apt install ffmpeg`
   - Windows: `winget install Gyan.FFmpeg`

---

## Instalace přes `uv` (Windows & Linux)

Vyber si **právě jeden** extra balíček podle své grafické karty (balíčky `onnxruntime-*` se vzájemně vylučují):

### NVIDIA GPU (Windows & Linux — CUDA 13, doporučeno pro nové drivery)

```bash
uv sync --extra cuda
```

### NVIDIA GPU (Windows & Linux — CUDA 12, pro starší drivery)

```bash
uv sync --extra cuda12
```

### Intel iGPU / Arc GPU (Linux & Windows — OpenVINO)

```bash
uv sync --extra openvino
```

> Na Linuxu vyžaduje Intel GPU driver / Level Zero runtime (`intel-compute-runtime`) a přístup k `/dev/dri/renderD128`.

### AMD Radeon GPU (Linux — ROCm)

```bash
uv sync --extra rocm
```

> Vyžaduje nainstalovaný ROCm runtime a podporovanou AMD GPU.

### AMD / Intel / NVIDIA na Windows (DirectML — DirectX 12)

```bash
uv sync --extra directml
```

> Nejsnazší volba pro AMD Radeon a Intel GPU na Windows bez složité instalace driverů.

### Pouze CPU (Windows & Linux)

```bash
uv sync --extra cpu
```

---

## Spuštění

### 1. Stažení AI modelů (volitelné z CLI, nebo jedním klikem ve Web UI)

```bash
# Stáhne povinné modely (buffalo_l, inswapper_128) + doporučený HD enhancer (gfpgan_1.4)
uv run kirkify-web download-models

# Nebo stáhnout úplně všechny včetně GPEN-BFR-512
uv run kirkify-web download-models --all
```

### 2. Kontrola hardwarové akcelerace (volitelné)

```bash
uv run kirkify-web check-hw
```

### 3. Spuštění webového serveru (naslouchá na `0.0.0.0:5475`)

```bash
uv run kirkify-web serve
```

Pak otevři v prohlížeči `http://localhost:5475` (nebo `http://<IP-tveho-PC>:5475` z jiného zařízení v síti / mobilu).

### Volitelné přepínače a proměnné prostředí

| Proměnná prostředí     | Výchozí hodnota | Popis                                                                                |
|------------------------|-----------------|--------------------------------------------------------------------------------------|
| `KIRKIFY_HOST`         | `0.0.0.0`       | Adresa pro bind serveru (`--host`)                                                   |
| `KIRKIFY_PORT`         | `5475`          | Port serveru (`--port`)                                                              |
| `KIRKIFY_DATA_DIR`     | `./data`        | Složka pro modely, vlastní zdrojové obličeje, `config.json` a `temp/` (`--data-dir`) |
| `KIRKIFY_API_KEY`      | *(prázdné)*     | Pokud je nastaveno, vyžaduje klíč pro UI, REST API i WebSocket (`--api-key`)         |
| `KIRKIFY_TEMP_TTL`     | `3600`          | Doba v sekundách, po které se vymažou dočasné cílové soubory a výstupy               |
| `KIRKIFY_CORS_ORIGINS` | `*`             | Povolené CORS originy (čárkou oddělené)                                              |

Příklad se zabezpečením přes API klíč:

```bash
uv run kirkify-web serve --host 0.0.0.0 --port 5475 --api-key "moje-tajne-heslo"
```

---

## API přehled (pro budoucí Docker & Android klienta)

Interaktivní Swagger dokumentace běží na `http://localhost:5475/docs`.

- `GET /api/v1/health` — stav serveru, fronty a připravenost modelů
- `GET /api/v1/hardware` — diagnostika ONNX Runtime + FFmpeg HW enkodérů/dekodérů
- `GET / PATCH /api/v1/settings` — čtení/změna trvalého nastavení v `data/config.json`
- `GET /api/v1/models`, `POST /api/v1/models/{id}/download`, `DELETE /api/v1/models/{id}` — správa AI modelů
- `GET / POST / DELETE /api/v1/faces`, `POST /api/v1/faces/{id}/detect` — knihovna zdrojových obličejů
- `POST /api/v1/media`, `POST /api/v1/media/{id}/detect`, `POST /api/v1/media/{id}/preview-swap` — dočasné cílové médium, detekce obličejů a 1-frame HD preview
- `POST / GET /api/v1/jobs`, `POST /api/v1/jobs/{id}/cancel`, `GET /api/v1/jobs/{id}/download` — fronta úloh a stažení výsledku
- `WS /ws/events` — živé události (`snapshot`, `job_update`, `model_update`)
