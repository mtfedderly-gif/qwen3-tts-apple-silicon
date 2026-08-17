"""
Qwen3-TTS Web UI - Local TTS on Apple Silicon (MLX)
Run: python3 webui.py
"""
import os, sys, gc, wave, warnings, glob, numpy as np
from datetime import datetime

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import gradio as gr
except ImportError:
    os.system(f"{sys.executable} -m pip install gradio")
    import gradio as gr

from mlx_audio.tts.utils import load_model
from mlx_audio.tts.generate import generate_audio

MODELS_DIR = os.path.join(os.getcwd(), "models")
OUTPUT_DIR = os.path.join(os.getcwd(), "outputs", "webui")
SAMPLE_RATE = 24000
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_REG = {
    "0.6B CustomVoice": "Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
    "0.6B VoiceDesign": "Qwen3-TTS-12Hz-0.6B-VoiceDesign-8bit",
    "0.6B Base (Clone)": "Qwen3-TTS-12Hz-0.6B-Base-8bit",
    "1.7B CustomVoice": "Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit",
    "1.7B VoiceDesign": "Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit",
    "1.7B Base (Clone)": "Qwen3-TTS-12Hz-1.7B-Base-8bit",
}

SPEAKERS = {
    "English": ["ryan", "aiden", "ethan", "chelsie", "serena", "vivian"],
    "Chinese": ["vivian", "serena", "uncle_fu", "dylan", "eric"],
    "Japanese": ["ono_anna"],
    "Korean": ["sohee"],
}

LANGS = ["English","Chinese","Japanese","Korean","German","French","Russian","Portuguese","Spanish","Italian"]

_cache = {"name": None, "result": None}

def resolve_path(folder):
    p = os.path.join(MODELS_DIR, folder)
    if not os.path.exists(p): return None
    s = os.path.join(p, "snapshots")
    if os.path.exists(s):
        subs = [f for f in os.listdir(s) if not f.startswith(".")]
        if subs: return os.path.join(s, subs[0])
    return p

def get_available(kind):
    return [k for k,v in MODEL_REG.items() if kind in k and resolve_path(v)]

def load_m(label):
    if label is None or label == "None":
        raise gr.Error("No model selected. Download a model first.")
    folder = MODEL_REG[label]
    if _cache["name"] == folder and _cache["result"] is not None:
        return _cache["result"]
    _cache["result"] = None; gc.collect()
    path = resolve_path(folder)
    if not path: raise gr.Error(f"Model not found: {folder}")
    result = load_model(path)
    _cache.update(name=folder, result=result)
    return result

def read_wav(path):
    """Read a wav file and return numpy array."""
    with wave.open(path, "r") as w:
        frames = w.readframes(w.getnframes())
        sr = w.getframerate()
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32767.0
    return sr, arr

def find_latest_wav():
    """Find the most recently created audio_*.wav file."""
    candidates = glob.glob("audio_*.wav")
    if not candidates: return None
    return max(candidates, key=os.path.getmtime)

def run_and_get_audio(kw):
    """Run generate_audio and capture the output wav file."""
    # Clean up old audio files first
    for f in glob.glob("audio_*.wav"):
        try: os.remove(f)
        except: pass
    # Run generation
    result = generate_audio(**kw)
    # If it returns a generator, consume it
    if result is not None:
        try:
            for _ in result:
                pass
        except TypeError:
            pass
    # Find the saved file
    wav_path = find_latest_wav()
    if not wav_path:
        raise gr.Error("Generation failed, no audio file produced.")
    sr, arr = read_wav(wav_path)
    # Move to our output dir
    ts = datetime.now().strftime("%H-%M-%S")
    dest = os.path.join(OUTPUT_DIR, f"{ts}_output.wav")
    os.rename(wav_path, dest)
    return (sr, arr), dest

def gen_custom(model_label, text, lang, speaker, style):
    if not text.strip(): raise gr.Error("Enter some text.")
    loaded = load_m(model_label)
    kw = dict(text=text.strip(), voice=speaker.lower(), language=lang.lower(), speed=1.0)
    if style.strip(): kw["instruct"] = style.strip()
    if isinstance(loaded, tuple):
        if len(loaded) >= 3: kw["model"], kw["processor"], kw["tokenizer"] = loaded[0], loaded[1], loaded[2]
        elif len(loaded) == 2: kw["model"], kw["processor"] = loaded
    else:
        kw["model"] = loaded
    return run_and_get_audio(kw)

def gen_design(model_label, text, lang, desc):
    if not text.strip(): raise gr.Error("Enter some text.")
    if not desc.strip(): raise gr.Error("Describe the voice.")
    loaded = load_m(model_label)
    kw = dict(text=text.strip(), language=lang.lower(), speed=1.0, voice_description=desc.strip())
    if isinstance(loaded, tuple):
        if len(loaded) >= 3: kw["model"], kw["processor"], kw["tokenizer"] = loaded[0], loaded[1], loaded[2]
        elif len(loaded) == 2: kw["model"], kw["processor"] = loaded
    else:
        kw["model"] = loaded
    return run_and_get_audio(kw)

def gen_clone(model_label, text, lang, ref_audio, ref_text):
    if not text.strip(): raise gr.Error("Enter some text.")
    if ref_audio is None: raise gr.Error("Upload reference audio.")
    loaded = load_m(model_label)
    kw = dict(text=text.strip(), language=lang.lower(), speed=1.0, ref_audio=ref_audio)
    if ref_text.strip(): kw["ref_text"] = ref_text.strip()
    if isinstance(loaded, tuple):
        if len(loaded) >= 3: kw["model"], kw["processor"], kw["tokenizer"] = loaded[0], loaded[1], loaded[2]
        elif len(loaded) == 2: kw["model"], kw["processor"] = loaded
    else:
        kw["model"] = loaded
    return run_and_get_audio(kw)

def update_spk(lang):
    c = SPEAKERS.get(lang, ["ryan"])
    return gr.Dropdown(choices=c, value=c[0])

css = ".gradio-container{max-width:900px!important;margin:auto!important} footer{display:none!important}"

with gr.Blocks(css=css, title="Qwen3-TTS Studio", theme=gr.themes.Soft()) as app:
    gr.Markdown("# Qwen3-TTS Studio\n**Local TTS on Apple Silicon** | MLX")
    with gr.Tabs():
        with gr.Tab("Custom Voice"):
            cm = get_available("CustomVoice")
            with gr.Row():
                with gr.Column(scale=2):
                    cv_m = gr.Dropdown(choices=cm or ["None"], value=cm[0] if cm else None, label="Model")
                    cv_t = gr.Textbox(label="Text", placeholder="Type what you want to hear...", lines=4)
                    with gr.Row():
                        cv_l = gr.Dropdown(choices=LANGS, value="English", label="Language")
                        cv_s = gr.Dropdown(choices=SPEAKERS["English"], value="ryan", label="Speaker")
                    cv_st = gr.Textbox(label="Style (optional)", placeholder="e.g. Excited and happy, speaking fast")
                    cv_b = gr.Button("Generate", variant="primary", size="lg")
                with gr.Column(scale=1):
                    cv_a = gr.Audio(label="Output", type="numpy")
                    cv_f = gr.File(label="Download WAV")
            cv_l.change(update_spk, cv_l, cv_s)
            cv_b.click(gen_custom, [cv_m, cv_t, cv_l, cv_s, cv_st], [cv_a, cv_f])

        with gr.Tab("Voice Design"):
            dm = get_available("VoiceDesign")
            if not dm: gr.Markdown("**No VoiceDesign model.** Download one to use this tab.")
            with gr.Row():
                with gr.Column(scale=2):
                    vd_m = gr.Dropdown(choices=dm or ["None"], value=dm[0] if dm else None, label="Model")
                    vd_t = gr.Textbox(label="Text", placeholder="Type what you want to hear...", lines=4)
                    vd_l = gr.Dropdown(choices=LANGS, value="English", label="Language")
                    vd_d = gr.Textbox(label="Voice Description", placeholder="e.g. A deep gravelly narrator voice", lines=2)
                    vd_b = gr.Button("Generate", variant="primary", size="lg")
                with gr.Column(scale=1):
                    vd_a = gr.Audio(label="Output", type="numpy")
                    vd_f = gr.File(label="Download WAV")
            vd_b.click(gen_design, [vd_m, vd_t, vd_l, vd_d], [vd_a, vd_f])

        with gr.Tab("Voice Cloning"):
            bm = get_available("Base")
            if not bm: gr.Markdown("**No Base model.** Download one to use this tab.")
            with gr.Row():
                with gr.Column(scale=2):
                    vc_m = gr.Dropdown(choices=bm or ["None"], value=bm[0] if bm else None, label="Model")
                    vc_t = gr.Textbox(label="Text to Speak", placeholder="What should the cloned voice say?", lines=4)
                    vc_l = gr.Dropdown(choices=LANGS, value="English", label="Language")
                    vc_r = gr.Audio(label="Reference Audio (3-30 sec)", type="filepath")
                    vc_rt = gr.Textbox(label="Reference Transcript (optional)", placeholder="Words spoken in the clip...", lines=2)
                    vc_b = gr.Button("Clone and Generate", variant="primary", size="lg")
                with gr.Column(scale=1):
                    vc_a = gr.Audio(label="Output", type="numpy")
                    vc_f = gr.File(label="Download WAV")
            vc_b.click(gen_clone, [vc_m, vc_t, vc_l, vc_r, vc_rt], [vc_a, vc_f])

    gr.Markdown("---\nAudio saved to `outputs/webui/`")

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860, share=False, inbrowser=True)
