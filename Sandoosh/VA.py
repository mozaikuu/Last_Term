
import hashlib
import os

print(
    "Loading libraries (numpy/sklearn/librosa first; PyTorch loads with Whisper)…",
    flush=True,
)

print("  numpy, sklearn, joblib…", flush=True)
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

print("  librosa, pydub…", flush=True)
import librosa
from pydub import AudioSegment

print("Core imports done.", flush=True)

# ## 2. Configuration
# 
# Paths, API key env var, user profiles, placeholders for loaded models.
# 

os.environ["CEREBRAS_API_KEY"] = "csk-4yc5m5mne3w55kj2pv24e3w2cn9c82c62cxpthy2xmm3hhye"

DATASET_PATH = "my_voice_dataset"
SPEAKER_CACHE_DIR = os.path.join(DATASET_PATH, ".speaker_cache")
SPEAKER_MODEL_PATH = os.path.join(SPEAKER_CACHE_DIR, "rf.joblib")
SPEAKER_FP_PATH = os.path.join(SPEAKER_CACHE_DIR, "dataset_fp.txt")
WHISPER_MODEL_NAME = os.environ.get("WHISPER_MODEL", "base")

user_data = {
    "Ahmed": "Ahmed likes football and always asks about sports.",
    "Sandy": "Sandy is skilled in AI and works on Machine Learning projects.",
    "Basma": "Basma loves reading and cultural content.",
    "Ebrahim": "Ebrahim is interested in technology and programming.",
}

allowed_users = list(user_data.keys())
labels_map = {name: idx for idx, name in enumerate(user_data.keys())}

CONFIDENCE_THRESHOLD = 0.7

model = None
whisper_model = None
_cerebras_client = None

# ## 3. Dataset — discover files, fingerprint audio → MFCC
# 
# - **Discover**: walk `train/` and `test/` under `DATASET_PATH`.
# - **Fingerprint**: hash path + mtime + size to invalidate the speaker cache when files change.
# - **Audio**: pydub for m4a/mp4/aac; librosa for formats like wav.
# - **Features**: 40 MFCCs, time-averaged to one vector per clip.
# 

def _collect_dataset_files():
    file_paths = []
    labels = []
    for split in ["train", "test"]:
        split_path = os.path.join(DATASET_PATH, split)
        if not os.path.isdir(split_path):
            continue
        for person in os.listdir(split_path):
            person_path = os.path.join(split_path, person)
            if not os.path.isdir(person_path):
                continue
            for file in os.listdir(person_path):
                file_paths.append(os.path.join(person_path, file))
                labels.append(labels_map[person])
    return file_paths, labels


def _dataset_fingerprint(file_paths):
    h = hashlib.sha256()
    for path in sorted(file_paths):
        rel = os.path.relpath(path, start=os.getcwd())
        try:
            st = os.stat(path)
        except OSError:
            continue
        h.update(rel.encode("utf-8", errors="replace"))
        h.update(str(int(st.st_mtime_ns)).encode())
        h.update(str(st.st_size).encode())
    return h.hexdigest()


def _load_audio_samples(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in [".mp4", ".m4a", ".aac"]:
        audio = AudioSegment.from_file(path)
        audio = audio.set_channels(1).set_frame_rate(16000)
        return np.array(audio.get_array_of_samples(), dtype=np.float32) / 32768.0
    samples, _ = librosa.load(path, sr=16000)
    return samples


def _mfcc_vector_from_samples(samples):
    mfcc = librosa.feature.mfcc(y=samples, sr=16000, n_mfcc=40)
    return np.mean(mfcc.T, axis=0)

# ### Optional: peek at the dataset
# 

paths, labs = _collect_dataset_files()
print(f"Files: {len(paths)}, labels: {len(labs)}")
if paths:
    print("Example:", paths[0])

# ## 4. Speaker identification — RandomForest + disk cache
# 

def _ensure_speaker_model():
    global model
    if model is not None:
        return

    file_paths, labels = _collect_dataset_files()
    if not file_paths:
        raise FileNotFoundError(f"No audio files found under {DATASET_PATH!r}")

    fp = _dataset_fingerprint(file_paths)
    if os.path.isfile(SPEAKER_MODEL_PATH) and os.path.isfile(SPEAKER_FP_PATH):
        with open(SPEAKER_FP_PATH, encoding="utf-8") as f:
            cached = f.read().strip()
        if cached == fp:
            print("Loading speaker classifier from cache…", flush=True)
            model = joblib.load(SPEAKER_MODEL_PATH)
            return

    print(
        "Training speaker classifier (one-time; cached afterward). "
        f"Processing {len(file_paths)} files…",
        flush=True,
    )
    X = []
    y = np.array(labels)
    n = len(file_paths)
    for i, path in enumerate(file_paths):
        if (i + 1) % max(1, n // 10) == 0 or i == 0 or i == n - 1:
            print(f"  MFCC features {i + 1}/{n}", flush=True)
        samples = _load_audio_samples(path)
        X.append(_mfcc_vector_from_samples(samples))

    X = np.array(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    os.makedirs(SPEAKER_CACHE_DIR, exist_ok=True)
    joblib.dump(model, SPEAKER_MODEL_PATH)
    with open(SPEAKER_FP_PATH, "w", encoding="utf-8") as f:
        f.write(fp)
    print("Speaker classifier trained and saved to cache.", flush=True)

# ## 5. LLM client — Cerebras (lazy)
# 

def _get_cerebras():
    global _cerebras_client
    if _cerebras_client is None:
        print("Initializing Cerebras client…", flush=True)
        from cerebras.cloud.sdk import Cerebras

        _cerebras_client = Cerebras(api_key=os.environ["CEREBRAS_API_KEY"])
    return _cerebras_client

# ## 6. Speech-to-text — Whisper (lazy)
# 

def _resolve_whisper_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _ensure_whisper_model():
    global whisper_model
    if whisper_model is not None:
        return

    print("  PyTorch + Whisper (first load can take ~30–90s)…", flush=True)
    import whisper

    device = _resolve_whisper_device()
    print(f"Whisper device: {device}", flush=True)
    print(
        f"Loading Whisper {WHISPER_MODEL_NAME!r} (may download weights)…",
        flush=True,
    )
    whisper_model = whisper.load_model(WHISPER_MODEL_NAME, device=device)
    print("Whisper ready.", flush=True)

# ## 7. End-to-end — speaker → transcript → chat
# 

def predict_speaker(file_path):
    _ensure_speaker_model()

    samples = _load_audio_samples(file_path)
    mfcc_mean = _mfcc_vector_from_samples(samples).reshape(1, -1)

    probas = model.predict_proba(mfcc_mean)[0]
    max_proba = np.max(probas)

    if max_proba < CONFIDENCE_THRESHOLD:
        return None

    label_idx = model.predict(mfcc_mean)[0]

    for name, idx in labels_map.items():
        if idx == label_idx:
            return name
    return None


def transcribe_audio(file_path):
    _ensure_whisper_model()

    ext = os.path.splitext(file_path)[1].lower()
    if ext in [".mp4", ".m4a", ".aac"]:
        audio = AudioSegment.from_file(file_path)
        audio = audio.set_channels(1).set_frame_rate(16000)
        temp_wav = "temp_audio.wav"
        audio.export(temp_wav, format="wav")
        result = whisper_model.transcribe(temp_wav, language="en")
        os.remove(temp_wav)
    else:
        result = whisper_model.transcribe(file_path, language="en")
    return result["text"]


def smart_llm_response(file_path):
    person = predict_speaker(file_path)

    if person not in allowed_users:
        return "I don't recognize you. I cannot talk to you."

    transcript = transcribe_audio(file_path)

    prompt = f"""
Person: {person}
Info: {user_data[person]}
Transcript: {transcript}
Answer based on the transcript above.
"""
    response = _get_cerebras().chat.completions.create(
        model="llama3.1-8b",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
        max_completion_tokens=150,
        temperature=0.7,
    )
    return response.choices[0].message.content.strip()

# ## 8. Demo — same test clips as `voice_assistant.py`
# 

test_audio_file1 = "my_voice_dataset/test/Sandy/sandy (1).aac"
test_audio_file2 = "my_voice_dataset/test/Ahmed/Ahmed (1).m4a"
test_audio_file3 = "my_voice_dataset/test/Basma/Basma (1).mp4"
test_audio_file4 = "my_voice_dataset/test/Ebrahim/Ebrahim (1).mp4"
test_audio_file5 = "stranger.mp4"

print("Running test clips…", flush=True)
answer1 = smart_llm_response(test_audio_file1)
print("Sandy:")
print(answer1)
print("--------------------------------")
answer2 = smart_llm_response(test_audio_file2)
print("Ahmed:")
print(answer2)
print("--------------------------------")
answer3 = smart_llm_response(test_audio_file3)
print("Basma:")
print(answer3)
print("--------------------------------")
answer4 = smart_llm_response(test_audio_file4)
print("Ebrahim:")
print(answer4)
print("--------------------------------")
answer5 = smart_llm_response(test_audio_file5)
print("Stranger:")
print(answer5)

# ## 9. Live microphone
# 
# Requires **sounddevice** (`pip install sounddevice`). Records from your default microphone at **16 kHz**, writes a short WAV file, then runs `smart_llm_response` (speaker ID → Whisper → Cerebras). Allow microphone access if Windows asks.
# 
# **Re-run the code cell** each time you want to speak. Increase `RECORD_SECONDS` if you need more time per utterance.

import tempfile
import wave

try:
    import sounddevice as sd
except ImportError as e:
    raise ImportError(
        "Install sounddevice for live mic: pip install sounddevice"
    ) from e

SAMPLE_RATE = 16000
RECORD_SECONDS = 8  # increase if you need longer prompts


def record_mic_to_wav(path: str) -> None:
    print(f"Recording {RECORD_SECONDS}s — speak now…", flush=True)
    audio = sd.rec(
        int(RECORD_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    audio = np.clip(audio.flatten(), -1.0, 1.0)
    pcm = (audio * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


fd, live_wav = tempfile.mkstemp(suffix=".wav")
os.close(fd)
try:
    record_mic_to_wav(live_wav)
    print("Processing…", flush=True)
    live_reply = smart_llm_response(live_wav)
    print("---")
    print(live_reply)
finally:
    try:
        os.remove(live_wav)
    except OSError:
        pass


