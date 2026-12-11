import os
import re
import sqlite3
import tempfile
import shutil
from datetime import datetime
from typing import List, Optional

import numpy as np
import librosa
import yt_dlp
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="Iza — Estúdio Orquestral")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
SQLITE_PATH = os.getenv("SQLITE_PATH", "iza_studio.db")

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except ImportError:
    psycopg2 = None
    RealDictCursor = None


def get_db_connection():
    if DATABASE_URL and psycopg2 is not None:
        conn = psycopg2.connect(DATABASE_URL)
        return conn, "postgres"
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    return conn, "sqlite"


def init_db():
    conn, kind = get_db_connection()
    cur = conn.cursor()
    if kind == "postgres":
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS composicoes (
                id SERIAL PRIMARY KEY,
                titulo TEXT NOT NULL,
                compositor TEXT NOT NULL,
                bpm INTEGER NOT NULL DEFAULT 104,
                compasso TEXT NOT NULL DEFAULT '4/4',
                dados_json TEXT NOT NULL,
                atualizado_em TEXT NOT NULL
            )
            """
        )
    else:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS composicoes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                titulo TEXT NOT NULL,
                compositor TEXT NOT NULL,
                bpm INTEGER NOT NULL DEFAULT 104,
                compasso TEXT NOT NULL DEFAULT '4/4',
                dados_json TEXT NOT NULL,
                atualizado_em TEXT NOT NULL
            )
            """
        )
    conn.commit()
    cur.close()
    conn.close()


init_db()


class ComposicaoIn(BaseModel):
    id: Optional[int] = None
    titulo: str
    compositor: str = "Maiza Dos Santos Leão"
    bpm: int = 104
    compasso: str = "4/4"
    dados_json: str


@app.get("/health")
@app.get("/api/health")
def health_check():
    return {"status": "ok", "app": "Iza — Estúdio Orquestral"}


@app.get("/api/composicoes")
def listar_composicoes():
    conn, kind = get_db_connection()
    cur = conn.cursor(cursor_factory=RealDictCursor) if kind == "postgres" else conn.cursor()
    cur.execute(
        "SELECT id, titulo, compositor, bpm, compasso, dados_json, atualizado_em FROM composicoes ORDER BY id DESC"
    )
    rows = [dict(r) for r in cur.fetchall()]
    cur.close()
    conn.close()
    return rows


@app.post("/api/composicoes")
def salvar_composicao(item: ComposicaoIn):
    agora = datetime.now().strftime("%d/%m/%Y %H:%M")
    conn, kind = get_db_connection()
    cur = conn.cursor()

    if item.id:
        if kind == "postgres":
            cur.execute(
                """
                UPDATE composicoes
                SET titulo=%s, compositor=%s, bpm=%s, compasso=%s, dados_json=%s, atualizado_em=%s
                WHERE id=%s
                """,
                (item.titulo, item.compositor, item.bpm, item.compasso, item.dados_json, agora, item.id),
            )
        else:
            cur.execute(
                """
                UPDATE composicoes
                SET titulo=?, compositor=?, bpm=?, compasso=?, dados_json=?, atualizado_em=?
                WHERE id=?
                """,
                (item.titulo, item.compositor, item.bpm, item.compasso, item.dados_json, agora, item.id),
            )
        comp_id = item.id
    else:
        if kind == "postgres":
            cur.execute(
                """
                INSERT INTO composicoes (titulo, compositor, bpm, compasso, dados_json, atualizado_em)
                VALUES (%s, %s, %s, %s, %s, %s) RETURNING id
                """,
                (item.titulo, item.compositor, item.bpm, item.compasso, item.dados_json, agora),
            )
            comp_id = cur.fetchone()[0]
        else:
            cur.execute(
                """
                INSERT INTO composicoes (titulo, compositor, bpm, compasso, dados_json, atualizado_em)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (item.titulo, item.compositor, item.bpm, item.compasso, item.dados_json, agora),
            )
            comp_id = cur.lastrowid

    conn.commit()
    cur.close()
    conn.close()
    return {"id": comp_id, "atualizado_em": agora}


@app.delete("/api/composicoes/{comp_id}")
def excluir_composicao(comp_id: int):
    conn, kind = get_db_connection()
    cur = conn.cursor()
    if kind == "postgres":
        cur.execute("DELETE FROM composicoes WHERE id=%s", (comp_id,))
    else:
        cur.execute("DELETE FROM composicoes WHERE id=?", (comp_id,))
    conn.commit()
    cur.close()
    conn.close()
    return {"deleted": comp_id}


SHARP_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_to_note_dict(midi_val: int) -> dict:
    midi_val = max(36, min(96, int(round(midi_val))))
    step = SHARP_NAMES[midi_val % 12]
    octave = (midi_val // 12) - 1
    return {"midi": midi_val, "step": step, "octave": octave}


def quantize_beats_to_tokens(beats: float) -> List[tuple]:
    """Converte uma duração em tempos de semínima em uma lista de figuras musicais (duration, dotted)."""
    if beats <= 0.15:
        return []
    tokens = []
    remaining = round(beats * 4.0) / 4.0  # arredonda para múltiplo de semicolcheia (0.25)
    catalog = [
        (4.0, "w", False),
        (3.0, "h", True),
        (2.0, "h", False),
        (1.5, "q", True),
        (1.0, "q", False),
        (0.75, "8", True),
        (0.5, "8", False),
        (0.25, "16", False),
    ]
    safety = 0
    while remaining >= 0.24 and safety < 24:
        safety += 1
        matched = False
        for val, dur, dot in catalog:
            if remaining + 0.01 >= val:
                tokens.append((dur, dot))
                remaining -= val
                matched = True
                break
        if not matched:
            break
    return tokens


def transcrever_audio_completo(caminho_audio: str, transposicao: int = 0) -> dict:
    # Carrega até 240 segundos (4 minutos) para capturar trechos longos e vários compassos
    y, sr = librosa.load(caminho_audio, sr=22050, mono=True, duration=240.0)
    if y.size == 0:
        raise ValueError("Áudio vazio ou ilegível.")

    # Estima andamento (BPM)
    tempo_arr, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.atleast_1d(tempo_arr)[0]) if tempo_arr is not None else 104.0
    if not (45.0 <= bpm <= 210.0):
        bpm = 104.0
    bpm = int(round(bpm))
    beat_sec = 60.0 / bpm
    sixteenth_sec = beat_sec / 4.0

    # Calcula energia RMS para distinguir notas reais de pausas/silêncios
    hop_length = 512
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    noise_floor = max(0.008, float(np.percentile(rms, 18)) * 1.45)

    # Detecta ataques (onsets) com alta sensibilidade para não perder notas rápidas ou suaves
    onset_frames = librosa.onset.onset_detect(
        y=y,
        sr=sr,
        hop_length=hop_length,
        backtrack=True,
        delta=0.04,
        wait=2,
    )
    onset_times = list(librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop_length))
    total_dur = float(librosa.get_duration(y=y, sr=sr))

    if not onset_times:
        onset_times = [0.0]
    if onset_times[-1] < total_dur - 0.1:
        onset_times.append(total_dur)

    # Extrai contorno de pitch frame a frame (pyin) para dividir notas ligadas (legato)
    f0, voiced_flag, _ = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
        hop_length=hop_length,
    )
    frame_times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop_length)

    raw_intervals = []
    for idx in range(len(onset_times) - 1):
        t0 = onset_times[idx]
        t1 = onset_times[idx + 1]
        if t1 - t0 < sixteenth_sec * 0.65:
            continue

        # Subdivide o intervalo se houver mudança clara de nota sustentada (legato sem ataque)
        mask = (frame_times >= t0) & (frame_times < t1)
        seg_f0 = f0[mask]
        seg_t = frame_times[mask]
        valid = ~np.isnan(seg_f0)

        if np.sum(valid) >= 4:
            midis = librosa.hz_to_midi(seg_f0[valid])
            v_times = seg_t[valid]
            sub_start = t0
            anchor_midi = float(np.median(midis[:2]))
            for m_val, vt in zip(midis[2:], v_times[2:]):
                if abs(m_val - anchor_midi) >= 1.35 and (vt - sub_start) >= sixteenth_sec * 0.85:
                    raw_intervals.append((sub_start, vt))
                    sub_start = vt
                    anchor_midi = float(m_val)
            raw_intervals.append((sub_start, t1))
        else:
            raw_intervals.append((t0, t1))

    eventos = []
    cursor_time = 0.0

    # Pausa inicial se a primeira nota começar depois do tempo 1
    if raw_intervals and raw_intervals[0][0] >= sixteenth_sec * 0.9:
        init_beats = raw_intervals[0][0] / beat_sec
        for dur, dot in quantize_beats_to_tokens(init_beats):
            eventos.append(
                {
                    "midi": 71,
                    "step": "B",
                    "octave": 4,
                    "duration": dur,
                    "dotted": dot,
                    "isRest": True,
                }
            )
        cursor_time = raw_intervals[0][0]

    for t0, t1 in raw_intervals:
        if len(eventos) >= 800:
            break

        # Se houver lacuna entre a nota anterior e a atual, insere pausas explícitas
        gap = t0 - cursor_time
        if gap >= sixteenth_sec * 0.85:
            for dur, dot in quantize_beats_to_tokens(gap / beat_sec):
                eventos.append(
                    {
                        "midi": 71,
                        "step": "B",
                        "octave": 4,
                        "duration": dur,
                        "dotted": dot,
                        "isRest": True,
                    }
                )

        seg_dur = t1 - t0
        beats = seg_dur / beat_sec
        tokens = quantize_beats_to_tokens(beats)
        if not tokens:
            cursor_time = t1
            continue

        # Verifica energia RMS e frequência fundamental do segmento
        f_start = librosa.time_to_frames(t0, sr=sr, hop_length=hop_length)
        f_end = max(f_start + 1, librosa.time_to_frames(t1, sr=sr, hop_length=hop_length))
        seg_rms = float(np.mean(rms[f_start:f_end])) if f_start < len(rms) else 0.0
        seg_f0 = f0[f_start:f_end] if f_start < len(f0) else np.array([])
        valid_f0 = seg_f0[~np.isnan(seg_f0)] if seg_f0.size > 0 else np.array([])

        if seg_rms < noise_floor or valid_f0.size == 0:
            # Trecho silencioso -> insere pausa
            for dur, dot in tokens:
                eventos.append(
                    {
                        "midi": 71,
                        "step": "B",
                        "octave": 4,
                        "duration": dur,
                        "dotted": dot,
                        "isRest": True,
                    }
                )
        else:
            midi_concert = float(np.median(librosa.hz_to_midi(valid_f0)))
            note_info = midi_to_note_dict(midi_concert + transposicao)
            for dur, dot in tokens:
                eventos.append(
                    {
                        "midi": note_info["midi"],
                        "step": note_info["step"],
                        "octave": note_info["octave"],
                        "duration": dur,
                        "dotted": dot,
                        "isRest": False,
                    }
                )

        cursor_time = t1

    # Completa o último compasso (4/4 padrão) com pausas para fechar a barra limpa
    dur_beats = {"w": 4.0, "h": 2.0, "q": 1.0, "8": 0.5, "16": 0.25}
    total_beats = sum(dur_beats.get(ev["duration"], 1.0) * (1.5 if ev["dotted"] else 1.0) for ev in eventos)
    rem_in_bar = (4.0 - (total_beats % 4.0)) % 4.0
    if rem_in_bar >= 0.24:
        for dur, dot in quantize_beats_to_tokens(rem_in_bar):
            eventos.append(
                {
                    "midi": 71,
                    "step": "B",
                    "octave": 4,
                    "duration": dur,
                    "dotted": dot,
                    "isRest": True,
                }
            )

    return {"bpm": bpm, "eventos": eventos}


@app.post("/api/transcrever-arquivo")
async def api_transcrever_arquivo(
    arquivo: UploadFile = File(...),
    transposicao: int = Form(0),
):
    tmp_dir = tempfile.mkdtemp(prefix="iza_audio_")
    try:
        ext = os.path.splitext(arquivo.filename or "audio.wav")[1] or ".wav"
        in_path = os.path.join(tmp_dir, f"entrada{ext}")
        with open(in_path, "wb") as f:
            f.write(await arquivo.read())

        resultado = transcrever_audio_completo(in_path, transposicao=transposicao)
        titulo_limpo = os.path.splitext(arquivo.filename or "Transcrição")[0]
        return {
            "titulo": titulo_limpo,
            "bpm": resultado["bpm"],
            "eventos": resultado["eventos"],
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Erro ao transcrever áudio: {exc}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/api/transcrever-youtube")
async def api_transcrever_youtube(
    url: str = Form(...),
    transposicao: int = Form(0),
):
    if not re.match(r"^https?://", url.strip()):
        raise HTTPException(status_code=400, detail="URL inválida.")

    tmp_dir = tempfile.mkdtemp(prefix="iza_yt_")
    try:
        out_tmpl = os.path.join(tmp_dir, "yt_audio.%(ext)s")
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": out_tmpl,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url.strip(), download=True)
            titulo = info.get("title") or "Transcrição YouTube"

        arquivos = [os.path.join(tmp_dir, f) for f in os.listdir(tmp_dir)]
        if not arquivos:
            raise ValueError("Não foi possível baixar o áudio do YouTube.")

        resultado = transcrever_audio_completo(arquivos[0], transposicao=transposicao)
        return {
            "titulo": titulo,
            "bpm": resultado["bpm"],
            "eventos": resultado["eventos"],
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Falha no YouTube: {exc}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def root_page():
    return FileResponse("static/index.html")