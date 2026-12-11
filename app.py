import os
import tempfile
from datetime import datetime
from typing import Optional

import librosa
import numpy as np
import yt_dlp
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

app = FastAPI(title="Iza — Estúdio Orquestral (Maiza Dos Santos Leão)")

# ==========================================================
# 1. BANCO DE DADOS (POSTGRESQL NA NUVEM / SQLITE LOCAL)
# ==========================================================
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./iza_local.db")
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, pool_pre_ping=True, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class Composicao(Base):
    __tablename__ = "composicoes"

    id = Column(Integer, primary_key=True, index=True)
    titulo = Column(String(200), default="Sem título")
    compositor = Column(String(200), default="Maiza Dos Santos Leão")
    bpm = Column(Integer, default=104)
    compasso = Column(String(20), default="4/4")
    dados_json = Column(Text, nullable=False)
    criado_em = Column(DateTime, default=datetime.utcnow)
    atualizado_em = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


Base.metadata.create_all(bind=engine)


class ComposicaoPayload(BaseModel):
    id: Optional[int] = None
    titulo: str
    compositor: str = "Maiza Dos Santos Leão"
    bpm: int = 104
    compasso: str = "4/4"
    dados_json: str


@app.get("/health")
def health():
    return {"status": "ok", "app": "Iza", "compositora": "Maiza Dos Santos Leão"}


@app.get("/api/composicoes")
def listar_composicoes():
    db = SessionLocal()
    try:
        registros = db.query(Composicao).order_by(Composicao.atualizado_em.desc()).all()
        return [
            {
                "id": r.id,
                "titulo": r.titulo,
                "compositor": r.compositor,
                "bpm": r.bpm,
                "compasso": r.compasso,
                "dados_json": r.dados_json,
                "atualizado_em": r.atualizado_em.strftime("%d/%m/%Y %H:%M"),
            }
            for r in registros
        ]
    finally:
        db.close()


@app.post("/api/composicoes")
def salvar_composicao(payload: ComposicaoPayload):
    db = SessionLocal()
    try:
        if payload.id:
            existente = db.query(Composicao).filter(Composicao.id == payload.id).first()
            if existente:
                existente.titulo = payload.titulo
                existente.compositor = payload.compositor
                existente.bpm = payload.bpm
                existente.compasso = payload.compasso
                existente.dados_json = payload.dados_json
                existente.atualizado_em = datetime.utcnow()
                db.commit()
                db.refresh(existente)
                return {"status": "atualizado", "id": existente.id}

        nova = Composicao(
            titulo=payload.titulo,
            compositor=payload.compositor,
            bpm=payload.bpm,
            compasso=payload.compasso,
            dados_json=payload.dados_json,
        )
        db.add(nova)
        db.commit()
        db.refresh(nova)
        return {"status": "criado", "id": nova.id}
    finally:
        db.close()


@app.delete("/api/composicoes/{comp_id}")
def excluir_composicao(comp_id: int):
    db = SessionLocal()
    try:
        item = db.query(Composicao).filter(Composicao.id == comp_id).first()
        if not item:
            raise HTTPException(status_code=404, detail="Composição não encontrada")
        db.delete(item)
        db.commit()
        return {"status": "excluido"}
    finally:
        db.close()


# ==========================================================
# 2. MOTOR DE TRANSCRIÇÃO MUSICAL (ÁUDIO / YOUTUBE -> NOTAS)
# ==========================================================
NOMES_NOTAS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_para_obj(midi_num: int):
    midi_num = max(36, min(96, int(midi_num)))
    oitava = (midi_num // 12) - 1
    nome = NOMES_NOTAS[midi_num % 12]
    return {"midi": midi_num, "step": nome, "octave": oitava}


def quantizar_duracao(segundos: float, bpm: float) -> str:
    duracao_seminima = 60.0 / max(40.0, min(240.0, bpm))
    razoes = {
        "w": 4.0 * duracao_seminima,
        "h": 2.0 * duracao_seminima,
        "q": 1.0 * duracao_seminima,
        "8": 0.5 * duracao_seminima,
        "16": 0.25 * duracao_seminima,
    }
    return min(razoes.keys(), key=lambda k: abs(razoes[k] - segundos))


def extrair_partitura_do_audio(caminho_audio: str, transposicao_semitons: int = 0, max_segundos: int = 45):
    y, sr = librosa.load(caminho_audio, sr=22050, duration=max_segundos, mono=True)
    if len(y) == 0:
        raise ValueError("Áudio vazio ou inválido.")

    tempo_arr, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm_detectado = float(np.atleast_1d(tempo_arr)[0])
    if bpm_detectado < 50 or bpm_detectado > 210:
        bpm_detectado = 104.0

    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, backtrack=True, units="frames")
    onset_times = librosa.frames_to_time(onset_frames, sr=sr)
    if len(onset_times) < 2:
        onset_times = np.arange(0, librosa.get_duration(y=y, sr=sr), 60.0 / bpm_detectado)

    f0, _, _ = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
    )
    times = librosa.times_like(f0, sr=sr)

    eventos = []
    for i in range(len(onset_times)):
        t_ini = onset_times[i]
        t_fim = onset_times[i + 1] if i + 1 < len(onset_times) else min(t_ini + 1.0, float(times[-1]))
        dur_seg = max(0.12, float(t_fim - t_ini))
        fig = quantizar_duracao(dur_seg, bpm_detectado)

        mask = (times >= t_ini) & (times < t_fim) & (~np.isnan(f0))
        if np.any(mask):
            freq_mediana = float(np.median(f0[mask]))
            midi_real = int(round(librosa.hz_to_midi(freq_mediana)))
            nota_info = midi_para_obj(midi_real + transposicao_semitons)
            eventos.append({"isRest": False, "duration": fig, "dotted": False, **nota_info})
        else:
            eventos.append({"isRest": True, "duration": fig, "dotted": False, "midi": 71, "step": "B", "octave": 4})

        if len(eventos) >= 96:
            break

    return {"bpm": round(bpm_detectado), "eventos": eventos}


@app.post("/api/transcrever-youtube")
def transcrever_youtube(url: str = Form(...), transposicao: int = Form(0), duracao_max: int = Form(45)):
    if "youtube.com" not in url and "youtu.be" not in url:
        raise HTTPException(status_code=400, detail="Informe um link válido do YouTube.")

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            ydl_opts = {
                "format": "bestaudio/best",
                "outtmpl": os.path.join(tmpdir, "musica.%(ext)s"),
                "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav", "preferredquality": "192"}],
                "noplaylist": True,
                "quiet": True,
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                titulo_video = info.get("title", "Arranjo do YouTube")

            wav_path = os.path.join(tmpdir, "musica.wav")
            if not os.path.exists(wav_path):
                raise RuntimeError("Falha ao converter o áudio para WAV.")

            resultado = extrair_partitura_do_audio(wav_path, transposicao, duracao_max)
            return {"titulo": titulo_video, **resultado}
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"YouTube bloqueou ou falhou no servidor ({str(e)}). Envie o arquivo de áudio direto ou grave pelo microfone.",
        )


@app.post("/api/transcrever-arquivo")
async def transcrever_arquivo(arquivo: UploadFile = File(...), transposicao: int = Form(0), duracao_max: int = Form(45)):
    try:
        sufixo = os.path.splitext(arquivo.filename or "audio.wav")[1] or ".wav"
        with tempfile.TemporaryDirectory() as tmpdir:
            caminho_temp = os.path.join(tmpdir, f"upload{sufixo}")
            conteudo = await arquivo.read()
            with open(caminho_temp, "wb") as f:
                f.write(conteudo)

            resultado = extrair_partitura_do_audio(caminho_temp, transposicao, duracao_max)
            titulo_limpo = os.path.splitext(arquivo.filename or "Transcrição")[0]
            return {"titulo": titulo_limpo, **resultado}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao analisar áudio: {str(e)}")


# ==========================================================
# 3. FRONTEND DA APLICAÇÃO IZA
# ==========================================================
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse("static/index.html")