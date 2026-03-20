from flask import Flask, render_template, request
import os
import uuid
import re
import numpy as np
import torch
import pyloudnorm as pyln

from TTS.api import TTS
from pydub import AudioSegment
from pydub.silence import detect_nonsilent

# =========================
# CONFIG
# =========================
SPEAKER_RAW = "audio/speaker.wav"
SPEAKER_PROCESSED = "audio/speaker_clean.wav"

OUTPUT_FOLDER = "static/output"
TEMP_FOLDER = "static/temp"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(TEMP_FOLDER, exist_ok=True)

app = Flask(__name__)


# =========================
# AUDIO PROCESSING
# =========================
def trim_edges(audio):
    ns = detect_nonsilent(audio, min_silence_len=400, silence_thresh=-50)
    if not ns:
        return audio
    start = max(0, ns[0][0] - 200)
    end = min(len(audio), ns[-1][1] + 200)
    return audio[start:end]


def lufs_normalize(audio):
    """Safe LUFS normalize without destroying waveform"""
    samples = np.array(audio.get_array_of_samples()).astype(np.float32)

    # convert int16 → float32 [-1,1]
    samples /= np.iinfo(np.int16).max

    meter = pyln.Meter(audio.frame_rate)
    loudness = meter.integrated_loudness(samples)

    normalized = pyln.normalize.loudness(samples, loudness, -23.0)

    # back to int16 safely
    normalized = np.clip(normalized, -1.0, 1.0)
    normalized = (normalized * np.iinfo(np.int16).max).astype(np.int16)

    return audio._spawn(normalized.tobytes())


def prepare_speaker():
    if not os.path.exists(SPEAKER_RAW):
        raise RuntimeError("speaker.wav missing inside /audio folder")

    print("Preparing speaker reference...")

    audio = AudioSegment.from_wav(SPEAKER_RAW)
    audio = audio.set_channels(1).set_frame_rate(24000)

    audio = trim_edges(audio)
    audio = lufs_normalize(audio)

    audio.export(SPEAKER_PROCESSED, format="wav")
    print("Speaker prepared ✔")


# =========================
# TEXT PROCESSING
# =========================
def clean_hindi_text(text):
    text = re.sub(r"[,.]", " । ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text.endswith("।"):
        text += "।"
    return text


def split_text(text):
    return re.findall(r".{1,220}[।!?]|.{1,220}$", text)


# =========================
# LOAD MODEL
# =========================
print("Loading XTTS model...")
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")

device = "cuda" if torch.cuda.is_available() else "cpu"
tts.to(device)

# support all TTS versions
model = tts.tts_model if hasattr(tts, "tts_model") else tts.synthesizer.tts_model

prepare_speaker()

print("Extracting conditioning latents...")
gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
    audio_path=SPEAKER_PROCESSED
)
print("Voice locked ✔")


# =========================
# GENERATE AUDIO
# =========================
def synthesize_chunk(text, output_path):

    result = model.inference(
        text=text,
        language="hi",
        gpt_cond_latent=gpt_cond_latent,
        speaker_embedding=speaker_embedding,
        temperature=0.55,
        top_k=40,
        top_p=0.85,
        repetition_penalty=2.0,
        length_penalty=1.0,
        speed=1.0,
    )

    wav = result["wav"] if isinstance(result, dict) else result

    wav_int16 = (wav * 32767).astype(np.int16)

    audio = AudioSegment(
        wav_int16.tobytes(), frame_rate=24000, sample_width=2, channels=1
    )

    audio.export(output_path, format="wav")


# =========================
# ROUTES
# =========================
@app.route("/", methods=["GET", "POST"])
def index():
    audio_file = None
    error = None
    text_value = ""

    if request.method == "POST":
        text_value = request.form.get("text", "").strip()

        if not text_value:
            error = "Please enter Hindi text"
        else:
            try:
                text = clean_hindi_text(text_value)
                chunks = split_text(text)

                final_audio = AudioSegment.silent(duration=250)

                for i, chunk in enumerate(chunks):
                    temp_path = os.path.join(TEMP_FOLDER, f"{i}.wav")

                    synthesize_chunk(chunk, temp_path)

                    seg = AudioSegment.from_wav(temp_path)
                    final_audio += seg + AudioSegment.silent(duration=120)

                out_name = f"{uuid.uuid4()}.wav"
                out_path = os.path.join(OUTPUT_FOLDER, out_name)

                final_audio.export(out_path, format="wav")
                audio_file = f"static/output/{out_name}"

            except Exception as e:
                error = str(e)

    return render_template(
        "index.html",
        audio_file=audio_file,
        error=error,
        text_value=text_value,
    )


# =========================
# START SERVER
# =========================
if __name__ == "__main__":
    app.run(debug=True, port=5000)
