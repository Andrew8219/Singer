"""CTC character posteriors of a vocal track (runs in the UltraSinger venv).

Part of tools/lyrics_chart.py (chart from the user's own lyrics).  This
script only does the part that needs torch + the wav2vec2 alignment model
(the same Russian model UltraSinger/WhisperX already use and cached):
per-frame log-probabilities of every character.  The actual alignment of
the lyrics (a CTC Viterbi over the WHOLE song) runs in Singer's venv in
numpy, so it is testable without torch.

The audio is processed in chunks: one pass over a 3-minute song would need
a transformer attention matrix over ~9000 frames (many GB).  Emissions are
local, so chunking loses nothing that matters; every frame gets its own
exact time in the output.

Usage (called by tools/lyrics_chart.py, not by hand):
    <ultrasinger venv>\\Scripts\\python.exe ctc_emissions.py --audio vocal.wav --out em.npz --lang ru
"""

import argparse
import os
import sys

# Same DLL setup as run_ultrasinger.py (torchcodec / FFmpeg on Windows).
if os.name == "nt":
    import sysconfig
    _tc = os.path.join(sysconfig.get_paths()["purelib"], "torchcodec")
    if os.path.isdir(_tc):
        os.add_dll_directory(_tc)
    _ff = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                       "ffmpeg-7.1-shared", "ffmpeg-7.1-full_build-shared", "bin")
    if os.path.isdir(_ff):
        os.add_dll_directory(os.path.abspath(_ff))

import numpy as np  # noqa: E402

SR = 16000
CHUNK_S = 20.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang", default="ru")
    ap.add_argument("--model", default=None, help="override the alignment model")
    args = ap.parse_args()

    import torch
    import whisperx

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = whisperx.load_align_model(
        language_code=args.lang, device=device, model_name=args.model)
    dictionary = meta["dictionary"]  # char -> index
    model_type = meta.get("type", "huggingface")
    blank = 0
    for ch, idx in dictionary.items():
        if ch in ("[pad]", "<pad>"):
            blank = idx
    vocab = [""] * (max(dictionary.values()) + 1)
    for ch, idx in dictionary.items():
        vocab[idx] = ch

    try:
        import soundfile as sf
        audio, sr = sf.read(args.audio, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SR:
            raise RuntimeError(f"expected {SR} Hz, got {sr}")
    except Exception:
        audio = whisperx.load_audio(args.audio)  # ffmpeg, 16 kHz mono

    chunk = int(CHUNK_S * SR)
    chunk -= chunk % 320  # whole wav2vec2 frames (20 ms stride)
    all_lp, all_t = [], []
    with torch.inference_mode():
        for start in range(0, len(audio), chunk):
            seg = audio[start:start + chunk]
            if len(seg) < 400:  # shorter than one wav2vec2 receptive field
                break
            wav = torch.from_numpy(np.ascontiguousarray(seg)).float()[None].to(device)
            if model_type == "torchaudio":
                em, _ = model(wav)
            else:
                em = model(wav).logits
            lp = torch.log_softmax(em, dim=-1)[0].float().cpu().numpy()
            all_lp.append(lp)
            # frame i covers samples [i*320, i*320+400): centre at i*20+12.5 ms
            all_t.append(1000.0 * start / SR + 20.0 * np.arange(lp.shape[0]) + 12.5)
    log_probs = np.concatenate(all_lp).astype(np.float32)
    t_ms = np.concatenate(all_t).astype(np.float64)
    np.savez_compressed(args.out, log_probs=log_probs, t_ms=t_ms,
                        vocab=np.array(vocab), blank=blank)
    print(f"emissions: {log_probs.shape[0]} frames x {log_probs.shape[1]} chars "
          f"({device}); blank={blank!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
