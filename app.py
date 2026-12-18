import base64
import importlib.util
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import librosa
import numpy as np
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
DB_PATH = os.path.join(BASE_DIR, "iza_partituras.db")

ALLOWED_YT_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
}

app = FastAPI(title="Iza — Estúdio Orquestral")

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

ORCHESTRAL_TEMPLATES = {
    "sax_quartet": {
        "label": "Quarteto de Saxofones (SATB)",
        "timeSig": "4/4",
        "bpm": 108,
        "instruments": [
            {"name": "Saxofone Soprano (Si♭)", "clef": "treble", "transpose": 2, "family": "reed", "volume": 1.0, "pan": -0.45},
            {"name": "Saxofone Alto (Mi♭)", "clef": "treble", "transpose": 9, "family": "reed", "volume": 1.0, "pan": -0.15},
            {"name": "Saxofone Tenor (Si♭)", "clef": "treble", "transpose": 14, "family": "reed", "volume": 1.0, "pan": 0.2},
            {"name": "Saxofone Barítono (Mi♭)", "clef": "treble", "transpose": 21, "family": "reed", "volume": 1.05, "pan": 0.45},
        ],
    },
    "chamber_strings": {
        "label": "Quarteto de Cordas / Câmara",
        "timeSig": "4/4",
        "bpm": 96,
        "instruments": [
            {"name": "Violino I", "clef": "treble", "transpose": 0, "family": "strings", "volume": 1.0, "pan": -0.55},
            {"name": "Violino II", "clef": "treble", "transpose": 0, "family": "strings", "volume": 0.95, "pan": -0.2},
            {"name": "Viola", "clef": "alto", "transpose": 0, "family": "strings", "volume": 0.95, "pan": 0.2},
            {"name": "Violoncelo", "clef": "bass", "transpose": 0, "family": "strings", "volume": 1.05, "pan": 0.5},
        ],
    },
    "symphonic_winds": {
        "label": "Banda Sinfônica (Madeiras & Metais)",
        "timeSig": "4/4",
        "bpm": 116,
        "instruments": [
            {"name": "Flauta Transversal", "clef": "treble", "transpose": 0, "family": "woodwind", "volume": 1.0, "pan": -0.5},
            {"name": "Clarinete (Si♭)", "clef": "treble", "transpose": 2, "family": "reed", "volume": 0.95, "pan": -0.25},
            {"name": "Saxofone Alto (Mi♭)", "clef": "treble", "transpose": 9, "family": "reed", "volume": 1.0, "pan": 0.0},
            {"name": "Trompete (Si♭)", "clef": "treble", "transpose": 2, "family": "brass", "volume": 0.95, "pan": 0.3},
            {"name": "Trompa (Fá)", "clef": "treble", "transpose": 7, "family": "brass", "volume": 0.9, "pan": -0.1},
            {"name": "Trombone", "clef": "bass", "transpose": 0, "family": "brass", "volume": 1.0, "pan": 0.5},
        ],
    },
    "brazilian_combo": {
        "label": "Combo Brasileiro / Choro & Jazz",
        "timeSig": "2/4",
        "bpm": 92,
        "instruments": [
            {"name": "Flauta Transversal", "clef": "treble", "transpose": 0, "family": "woodwind", "volume": 1.0, "pan": -0.35},
            {"name": "Saxofone Alto (Mi♭)", "clef": "treble", "transpose": 9, "family": "reed", "volume": 1.0, "pan": 0.35},
            {"name": "Piano / Teclado", "clef": "treble", "transpose": 0, "family": "piano", "volume": 0.95, "pan": 0.0},
        ],
    },
}


def init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    try:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS partituras (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                titulo TEXT NOT NULL,
                compositor TEXT DEFAULT 'Maiza Dos Santos Leão',
                bpm INTEGER DEFAULT 104,
                dados_json TEXT NOT NULL,
                criado_em TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                atualizado_em TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
    finally:
        conn.close()


init_db()


class PartituraPayload(BaseModel):
    id: Optional[int] = None
    titulo: Optional[str] = "Sem Título"
    compositor: Optional[str] = "Maiza Dos Santos Leão"
    bpm: Optional[int] = 104
    dados: Optional[Dict[str, Any]] = None


def _get_ffmpeg_exe() -> Optional[str]:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def _build_ytdlp_cmd() -> Optional[List[str]]:
    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]
    found = shutil.which("yt-dlp")
    if found:
        return [found]
    return None


def _get_ytdlp_version(ytdlp_cmd: Optional[List[str]]) -> Optional[str]:
    try:
        import yt_dlp

        return getattr(yt_dlp.version, "__version__", None)
    except Exception:
        pass
    if not ytdlp_cmd:
        return None
    try:
        res = subprocess.run(
            ytdlp_cmd + ["--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if res.returncode == 0:
            return (res.stdout or "").strip() or None
    except Exception:
        pass
    return None


def _get_proxy_url() -> Optional[str]:
    val = os.environ.get("YT_DLP_PROXY", "").strip()
    return val or None


def _normalizar_url_youtube(url: str) -> Tuple[Optional[str], Optional[str]]:
    raw = (url or "").strip()
    if not raw:
        return None, "Informe uma URL do YouTube."

    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        return None, "Informe uma URL válida começando com https://."

    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_YT_HOSTS:
        return None, "Informe um link válido do YouTube (youtube.com ou youtu.be)."

    video_id = ""
    path_parts = [p for p in parsed.path.split("/") if p]

    if host == "youtu.be" and path_parts:
        video_id = path_parts[0]
    elif path_parts and path_parts[0] == "watch":
        qs = parse_qs(parsed.query)
        video_id = (qs.get("v") or [""])[0]
    elif len(path_parts) >= 2 and path_parts[0] in ("shorts", "live", "embed"):
        video_id = path_parts[1]
    else:
        qs = parse_qs(parsed.query)
        video_id = (qs.get("v") or [""])[0]

    video_id = video_id.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{6,20}", video_id):
        return None, "Não foi possível identificar o ID do vídeo nesse link do YouTube."

    return f"https://www.youtube.com/watch?v={video_id}", None


def _formatar_cookies_netscape(conteudo: str, origem: str) -> Tuple[Optional[str], Optional[str]]:
    texto = (conteudo or "").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not texto:
        return None, f"O cookies.txt ({origem}) está vazio."

    if texto.startswith("[") or texto.startswith("{"):
        return (
            None,
            f"O cookies.txt ({origem}) está em JSON. Exporte no formato Netscape (# Netscape HTTP Cookie File).",
        )

    if "\t" not in texto or "youtube" not in texto.lower():
        return (
            None,
            f"O cookies.txt ({origem}) não parece conter cookies do YouTube no formato Netscape válido.",
        )

    if not texto.startswith("# Netscape HTTP Cookie File"):
        texto = "# Netscape HTTP Cookie File\n" + texto

    return texto + "\n", None


def _preparar_cookies_temporarios(tmp_dir: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    env_raw = os.environ.get("YOUTUBE_COOKIES", "").strip()
    if env_raw:
        candidato = env_raw.replace("\\n", "\n")
        if "\t" not in candidato:
            try:
                decodificado = base64.b64decode(env_raw).decode("utf-8", errors="replace")
                if "\t" in decodificado:
                    candidato = decodificado
            except Exception:
                pass
        formatado, erro = _formatar_cookies_netscape(candidato, "env:YOUTUBE_COOKIES")
        if erro:
            return None, "env:YOUTUBE_COOKIES", erro
        dest = os.path.join(tmp_dir, "cookies.txt")
        with open(dest, "w", encoding="utf-8", newline="\n") as f:
            f.write(formatado)
        return dest, "env:YOUTUBE_COOKIES", None

    fontes: List[Tuple[str, str]] = []
    env_file = os.environ.get("YOUTUBE_COOKIES_FILE", "").strip()
    if env_file:
        fontes.append((env_file, "env:YOUTUBE_COOKIES_FILE"))
    fontes.append(("/etc/secrets/cookies.txt", "render_secret (/etc/secrets/cookies.txt)"))
    fontes.append((os.path.join(BASE_DIR, "cookies.txt"), "arquivo_local (cookies.txt)"))

    for caminho, label in fontes:
        if os.path.isfile(caminho) and os.path.getsize(caminho) > 0:
            try:
                with open(caminho, "r", encoding="utf-8", errors="replace") as f:
                    bruto = f.read()
            except Exception as e:
                return None, label, f"Não foi possível ler os cookies em {label}: {e}"
            formatado, erro = _formatar_cookies_netscape(bruto, label)
            if erro:
                return None, label, erro
            dest = os.path.join(tmp_dir, "cookies.txt")
            with open(dest, "w", encoding="utf-8", newline="\n") as f:
                f.write(formatado)
            return dest, label, None

    return None, None, None


def _limpar_arquivos_parciais(tmp_dir: str) -> None:
    for nome in os.listdir(tmp_dir):
        if nome.startswith("yt_raw."):
            try:
                os.remove(os.path.join(tmp_dir, nome))
            except OSError:
                pass


def _resumir_erro_cli(output: str, limite: int = 240) -> str:
    linhas = [ln.strip() for ln in (output or "").splitlines() if ln.strip()]
    if not linhas:
        return "sem detalhes retornados."
    for ln in reversed(linhas):
        if "error" in ln.lower() or "erro" in ln.lower():
            return ln[:limite]
    return linhas[-1][:limite]


def _interpretar_erro_ytdlp(output: str, usou_cookies: bool) -> str:
    low = (output or "").lower()
    if "sign in to confirm" in low or "not a bot" in low or "cookies" in low:
        if usou_cookies:
            return (
                "Os cookies configurados não passaram pela verificação do YouTube "
                "(provavelmente expiraram). Exporte um novo cookies.txt em janela anônima "
                "(formato Netscape) e atualize o Secret File no Render."
            )
        return (
            "O YouTube bloqueou o IP do servidor (verificação anti-bot) e nenhum "
            "cookies.txt está configurado no Render. Adicione cookies.txt nos Secret Files "
            "do Render (ou envie o áudio pelo campo 'Arquivo de Áudio')."
        )
    if "private video" in low or "video unavailable" in low or "has been removed" in low:
        return "Vídeo indisponível, removido ou privado no YouTube."
    if "age" in low and "sign in" in low:
        return "Vídeo com restrição de idade no YouTube. Atualize o cookies.txt ou use 'Arquivo de Áudio'."
    return f"Falha ao baixar do YouTube: {_resumir_erro_cli(output)}"


def _converter_para_wav(input_path: str, wav_path: str) -> Optional[str]:
    ffmpeg_exe = _get_ffmpeg_exe()
    if not ffmpeg_exe:
        return (
            "ffmpeg não encontrado no servidor. "
            "Adicione 'imageio-ffmpeg' ao requirements.txt e faça novo deploy."
        )
    try:
        res = subprocess.run(
            [ffmpeg_exe, "-y", "-i", input_path, "-ar", "22050", "-ac", "1", wav_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return "Tempo esgotado ao converter o áudio com ffmpeg."
    except FileNotFoundError:
        return "Executável do ffmpeg não encontrado no servidor."

    if res.returncode != 0 or not os.path.exists(wav_path):
        detalhe = _resumir_erro_cli((res.stderr or "") + "\n" + (res.stdout or ""))
        return f"Falha ao converter o áudio com ffmpeg: {detalhe}"
    return None


@app.api_route("/health", methods=["GET", "HEAD"])
def health_check(request: Request):
    if request.method == "HEAD":
        return Response(status_code=200)
    return {"status": "ok"}


@app.api_route("/", methods=["GET", "HEAD"])
def index(request: Request):
    if request.method == "HEAD":
        return Response(status_code=200)
    index_file = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_file):
        raise HTTPException(status_code=404, detail="Arquivo static/index.html não encontrado.")
    return FileResponse(index_file, media_type="text/html; charset=utf-8")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/api/youtube-status")
def youtube_status():
    ytdlp_cmd = _build_ytdlp_cmd()
    ffmpeg_exe = _get_ffmpeg_exe()
    tmp_dir = tempfile.mkdtemp(prefix="iza_chk_")
    try:
        cookies_path, origem, erro_cookies = _preparar_cookies_temporarios(tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "ok": True,
        "yt_dlp_disponivel": bool(ytdlp_cmd),
        "yt_dlp_versao": _get_ytdlp_version(ytdlp_cmd),
        "ffmpeg_disponivel": bool(ffmpeg_exe),
        "cookies_configurados": bool(origem),
        "cookies_origem": origem,
        "cookies_formato_valido": (cookies_path is not None) if origem else None,
        "cookies_aviso": erro_cookies,
        "proxy_configurado": bool(_get_proxy_url()),
    }


@app.get("/api/templates")
def listar_templates():
    return ORCHESTRAL_TEMPLATES


@app.get("/api/partituras")
def listar_partituras():
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(
            "SELECT id, titulo, compositor, bpm, atualizado_em FROM partituras ORDER BY atualizado_em DESC, id DESC"
        )
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


@app.get("/api/partituras/{pid}")
def obter_partitura(pid: int):
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(
            "SELECT id, titulo, compositor, bpm, dados_json FROM partituras WHERE id = ?",
            (pid,),
        )
        row = cur.fetchone()
    finally:
        conn.close()

    if not row:
        raise HTTPException(status_code=404, detail="Partitura não encontrada")
    return {
        "id": row["id"],
        "titulo": row["titulo"],
        "compositor": row["compositor"],
        "bpm": row["bpm"],
        "dados": json.loads(row["dados_json"]),
    }


@app.post("/api/partituras")
def salvar_partitura(body: PartituraPayload):
    pid = body.id
    titulo = (body.titulo or "Sem Título").strip()
    compositor = (body.compositor or "Maiza Dos Santos Leão").strip()
    bpm = int(body.bpm or 104)
    dados = body.dados or {}
    dados_str = json.dumps(dados, ensure_ascii=False)

    conn = sqlite3.connect(DB_PATH)
    try:
        cur = conn.cursor()
        if pid:
            cur.execute("SELECT id FROM partituras WHERE id = ?", (pid,))
            if cur.fetchone():
                cur.execute(
                    """
                    UPDATE partituras
                    SET titulo = ?, compositor = ?, bpm = ?, dados_json = ?, atualizado_em = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (titulo, compositor, bpm, dados_str, pid),
                )
                conn.commit()
                return {"ok": True, "id": pid}

        cur.execute(
            """
            INSERT INTO partituras (titulo, compositor, bpm, dados_json)
            VALUES (?, ?, ?, ?)
            """,
            (titulo, compositor, bpm, dados_str),
        )
        new_id = cur.lastrowid
        conn.commit()
        return {"ok": True, "id": new_id}
    finally:
        conn.close()


@app.delete("/api/partituras/{pid}")
def excluir_partitura(pid: int):
    conn = sqlite3.connect(DB_PATH)
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM partituras WHERE id = ?", (pid,))
        conn.commit()
        return {"ok": True}
    finally:
        conn.close()


def _duracao_por_segundos(sec: float):
    if sec >= 1.5:
        return "h", 0
    if sec >= 0.85:
        return "q", 0
    if sec >= 0.42:
        return "8", 0
    return "16", 0


def _detectar_bpm(y: np.ndarray, sr: int) -> int:
    try:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        val = float(np.asarray(tempo).reshape(-1)[0])
        if 45 <= val <= 210:
            return int(round(val))
    except Exception:
        pass
    return 104


def _extrair_acordes_polifonicos(signal: np.ndarray, sr: int):
    hop = 2048
    pitches, mags = librosa.piptrack(y=signal, sr=sr, hop_length=hop, fmin=110.0, fmax=1760.0)
    times = librosa.frames_to_time(np.arange(pitches.shape[1]), sr=sr, hop_length=hop)
    step_sec = float(times[1] - times[0]) if len(times) > 1 else 0.1

    notes = []
    for idx in range(pitches.shape[1]):
        col_mags = mags[:, idx]
        col_pitches = pitches[:, idx]
        max_mag = float(np.max(col_mags)) if len(col_mags) else 0.0
        if max_mag <= 0:
            continue
        strong = np.where(col_mags >= max_mag * 0.45)[0]
        midi_set = set()
        for row_i in strong:
            freq = float(col_pitches[row_i])
            if 110.0 <= freq <= 1760.0:
                m = int(round(float(librosa.hz_to_midi(freq))))
                if 40 <= m <= 92:
                    midi_set.add(m)
        dur_code, dots = _duracao_por_segundos(max(0.25, step_sec * 4))
        if not midi_set:
            notes.append({"midi": 71, "pitches": [], "duration": dur_code, "dots": dots, "isRest": True})
        else:
            ordered = sorted(midi_set)[:4]
            notes.append({
                "midi": ordered[-1],
                "pitches": ordered,
                "duration": dur_code,
                "dots": dots,
                "isRest": False,
            })

    compact = []
    for item in notes:
        if compact and compact[-1]["isRest"] == item["isRest"] and compact[-1].get("pitches") == item.get("pitches"):
            if compact[-1]["duration"] == "16":
                compact[-1]["duration"] = "8"
            elif compact[-1]["duration"] == "8":
                compact[-1]["duration"] = "q"
            continue
        compact.append(item)

    return compact[:110]


def _transcrever_arquivo_audio(audio_path: str, mode: str = "mix"):
    sr = 22050
    y, _ = librosa.load(audio_path, sr=sr, mono=True)
    if y is None or len(y) < sr * 0.25:
        return [], 104

    detected_bpm = _detectar_bpm(y, sr)
    y_harmonic, _ = librosa.effects.hpss(y)

    if mode == "poly":
        return _extrair_acordes_polifonicos(y_harmonic, sr), detected_bpm

    signal = y_harmonic if mode == "mix" else y

    if mode == "mix":
        fmin = float(librosa.note_to_hz("C4"))
        fmax = float(librosa.note_to_hz("C7"))
    else:
        fmin = float(librosa.note_to_hz("E2"))
        fmax = float(librosa.note_to_hz("G6"))

    f0, voiced_flag, _ = librosa.yin(
        signal,
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        frame_length=2048,
        hop_length=512,
    )
    times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=512)

    raw_frames = []
    for t, freq, voiced in zip(times, f0, voiced_flag):
        if voiced and freq and np.isfinite(freq) and fmin <= freq <= fmax:
            midi = int(round(float(librosa.hz_to_midi(freq))))
            midi = max(36, min(96, midi))
            raw_frames.append((float(t), midi))
        else:
            raw_frames.append((float(t), None))

    if not raw_frames:
        return [], detected_bpm

    grouped = []
    cur_midi = raw_frames[0][1]
    start_t = raw_frames[0][0]
    end_t = raw_frames[0][0]

    for t, m in raw_frames[1:]:
        if m == cur_midi:
            end_t = t
        else:
            dur_s = max(0.12, end_t - start_t + 0.023)
            grouped.append((cur_midi, dur_s))
            cur_midi = m
            start_t = t
            end_t = t

    dur_s = max(0.12, end_t - start_t + 0.023)
    grouped.append((cur_midi, dur_s))

    notes = []
    for midi, dur_s in grouped:
        if dur_s < 0.14:
            continue
        dur_code, dots = _duracao_por_segundos(dur_s)
        if midi is None:
            notes.append({
                "midi": 71,
                "pitches": [],
                "duration": dur_code,
                "dots": dots,
                "isRest": True,
            })
        else:
            notes.append({
                "midi": midi,
                "pitches": [midi],
                "duration": dur_code,
                "dots": dots,
                "isRest": False,
            })

    return notes[:120], detected_bpm


@app.post("/api/transcrever-audio")
async def transcrever_audio(audio: UploadFile = File(...), mode: str = Form("mix")):
    mode_clean = (mode or "mix").strip().lower()
    tmp_dir = tempfile.mkdtemp(prefix="iza_audio_")

    try:
        raw_ext = os.path.splitext(audio.filename or "audio.wav")[1].lower()
        ext = raw_ext if re.fullmatch(r"\.[a-z0-9]{1,8}", raw_ext) else ".wav"
        in_path = os.path.join(tmp_dir, f"input{ext}")
        content = await audio.read()
        with open(in_path, "wb") as f:
            f.write(content)

        wav_path = os.path.join(tmp_dir, "converted.wav")
        erro_conv = _converter_para_wav(in_path, wav_path)
        if erro_conv:
            return {"error": erro_conv}

        notes, detected_bpm = _transcrever_arquivo_audio(wav_path, mode=mode_clean)
        return {"ok": True, "notes": notes, "detected_bpm": detected_bpm}
    except Exception as e:
        return {"error": str(e)}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/api/transcrever-youtube")
async def transcrever_youtube(request: Request):
    content_type = request.headers.get("content-type", "").lower()
    try:
        body = await request.json() if "application/json" in content_type else {}
    except Exception:
        body = {}

    url_bruta = str(body.get("url") or "").strip()
    mode = str(body.get("mode") or "mix").strip().lower()

    url, erro_url = _normalizar_url_youtube(url_bruta)
    if erro_url or not url:
        return {"error": erro_url or "URL do YouTube inválida."}

    ytdlp_cmd = _build_ytdlp_cmd()
    if not ytdlp_cmd:
        return {
            "error": (
                "yt-dlp não encontrado no servidor. "
                "Adicione 'yt-dlp' ao requirements.txt e faça novo deploy."
            )
        }

    tmp_dir = tempfile.mkdtemp(prefix="iza_yt_")
    try:
        cookies_path, _, erro_cookies = _preparar_cookies_temporarios(tmp_dir)
        if erro_cookies:
            return {"error": erro_cookies}

        proxy_url = _get_proxy_url()
        out_template = os.path.join(tmp_dir, "yt_raw.%(ext)s")

        if cookies_path:
            tentativas = [
                [],
                ["--extractor-args", "youtube:player_client=mweb,web"],
                ["--extractor-args", "youtube:player_client=tv,web"],
                ["--extractor-args", "youtube:player_client=web_safari"],
            ]
        else:
            tentativas = [
                [],
                ["--extractor-args", "youtube:player_client=tv"],
                ["--extractor-args", "youtube:player_client=android_vr"],
                ["--extractor-args", "youtube:player_client=ios"],
                ["--extractor-args", "youtube:player_client=mweb"],
                ["--extractor-args", "youtube:player_client=android,web"],
            ]

        base_args = [
            "-f",
            "bestaudio/best",
            "--no-playlist",
            "--no-warnings",
            "--no-cache-dir",
            "--socket-timeout",
            "20",
            "--retries",
            "2",
            "--extractor-retries",
            "1",
        ]
        if cookies_path:
            base_args.extend(["--cookies", cookies_path])
        if proxy_url:
            base_args.extend(["--proxy", proxy_url])

        ultimo_erro = ""
        baixou = False
        inicio = time.monotonic()

        for idx, extra_args in enumerate(tentativas):
            if idx > 0 and (time.monotonic() - inicio) > 70:
                break

            _limpar_arquivos_parciais(tmp_dir)
            cmd = ytdlp_cmd + base_args + extra_args + ["-o", out_template, "--", url]

            try:
                res = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=35,
                )
            except subprocess.TimeoutExpired:
                ultimo_erro = "Tempo esgotado ao baixar o áudio do YouTube."
                continue

            if res.returncode == 0:
                baixou = True
                break

            ultimo_erro = (res.stderr or "") + "\n" + (res.stdout or "")
            low = ultimo_erro.lower()
            if (
                "private video" in low
                or "video unavailable" in low
                or "has been removed" in low
                or "copyright" in low
            ):
                break

        if not baixou:
            return {"error": _interpretar_erro_ytdlp(ultimo_erro, usou_cookies=bool(cookies_path))}

        raw_files = [
            os.path.join(tmp_dir, f)
            for f in os.listdir(tmp_dir)
            if f.startswith("yt_raw.") and not f.endswith((".part", ".ytdl", ".temp"))
        ]
        if not raw_files:
            return {"error": "O yt-dlp finalizou sem salvar o arquivo de áudio."}

        wav_path = os.path.join(tmp_dir, "converted.wav")
        erro_conv = _converter_para_wav(raw_files[0], wav_path)
        if erro_conv:
            return {"error": erro_conv}

        notes, detected_bpm = _transcrever_arquivo_audio(wav_path, mode=mode)
        return {"ok": True, "notes": notes, "detected_bpm": detected_bpm}
    except Exception as e:
        return {"error": str(e)}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)