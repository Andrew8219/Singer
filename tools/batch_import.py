#!/usr/bin/env python3
"""Batch-convert every mp3 in singer/incoming/ into a Singer chart.

Run this with Singer's own venv python (same one Singer.bat uses):

    .venv\\Scripts\\python.exe tools\\batch_import.py

It shells out to tools/make_chart.py once per song (which itself shells out
to UltraSinger's venv for the actual ML pipeline), so this can take a long
time for a whole batch -- each song is a few minutes of Demucs + WhisperX
work. One song failing does not stop the batch; failures are collected and
printed at the end so they can be retried individually.

Artist/title below are reconstructed by hand from the transliterated
filenames in incoming/ (e.g. "Egor_Nats_-_MOJJ_DRUG" -> "Мой друг"). These
are best-effort -- if a title looks wrong once you see the generated chart,
fix it the same way the Martin - Временно chart was fixed: open the .txt
and edit the #ARTIST/#TITLE lines directly, no need to regenerate.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INCOMING = REPO_ROOT / "singer" / "incoming"
ULTRASINGER_VENV = REPO_ROOT / "tools" / "UltraSinger" / ".venv"
ULTRASINGER_ROOT = REPO_ROOT / "tools" / "UltraSinger"
OUTPUT_DIR = REPO_ROOT / "Songs"

# (filename in singer/incoming/, artist, title)
SONGS: list[tuple[str, str, str]] = [
    ("Egor_Nats_-_Devochka_LSD_57155734.mp3", "Егор Натс", "Девочка LSD"),
    ("EGOR_NATS_-_I_LUV_U_73096894.mp3", "Егор Натс", "I LUV U"),
    ("Egor_Nats_-_KHochu_k_tebe_55276885.mp3", "Егор Натс", "Хочу к тебе"),
    ("egor_nats_-_khvatit_72346255.mp3", "Егор Натс", "Хватит"),
    ("Egor_Nats_-_MOJJ_DRUG_68579914.mp3", "Егор Натс", "Мой друг"),
    ("Egor_Nats_-_pervyjj_sneg_71900171.mp3", "Егор Натс", "Первый снег"),
    ("Egor_Nats_-_Po_sokhranjonnym_kartinkam_64374664.mp3", "Егор Натс", "По сохранённым картинкам"),
    ("Egor_Nats_-_ryadom_so_mnojj_64375947.mp3", "Егор Натс", "Рядом со мной"),
    ("Egor_Nats_-_Ty_krasivaya_kak_osen_68579915.mp3", "Егор Натс", "Ты красивая как осень"),
    ("Egor_Nats_-_Ustal_64576594.mp3", "Егор Натс", "Устал"),
    ("Egor_Nats_-_YA_ne_khochu_vzroslet_64375949.mp3", "Егор Натс", "Я не хочу взрослеть"),
    ("Egor_Nats_-_Zeljonye_glaza_57594288.mp3", "Егор Натс", "Зелёные глаза"),
    ("Egor_Nats_anushik_-_belye_nochi_70291197.mp3", "Егор Натс, anushik", "Белые ночи"),
    ("Egor_Nats_ASAMMUELL_-_spasibo_67692595.mp3", "Егор Натс, ASAMMUELL", "Спасибо"),
    ("Egor_Nats_Mental_affection_-_Sovral_49872820.mp3", "Егор Натс, Mental affection", "Соврал"),
    ("Egor_Nats_Mental_affection_-_Ubegu_57594294.mp3", "Егор Натс, Mental affection", "Убегу"),
    ("Martin_-_celyjj_mir_80132915.mp3", "Martin", "Целый мир"),
    ("martin_-_chuzhie_rassvety_81137880.mp3", "Martin", "Чужие рассветы"),
    ("martin_-_fotkayu_na_glaza_78613486.mp3", "Martin", "Фоткаю на глаза"),
    ("martin_-_moya_lyubov_80834297.mp3", "Martin", "Моя любовь"),
    ("martin_-_pozovu_zvezdy_smotret_na_tebya_79538308.mp3", "Martin", "Позову звёзды смотреть на тебя"),
    ("Martin_-_slovno_v_parizhe_80180619.mp3", "Martin", "Словно в Париже"),
    ("martin_-_ty_sluchilas_79202818.mp3", "Martin", "Ты случилась"),
    ("Martin_-_zhdu_tebya_79460649.mp3", "Martin", "Жду тебя"),
    ("martin_Luverance_-_chto_so_mnojj_78613487.mp3", "Martin, Luverance", "Что со мной"),
]


def safe_name(s: str) -> str:
    return "".join(c for c in s if c.isalnum() or c in " -_")


def already_done(artist: str, title: str) -> bool:
    target = OUTPUT_DIR / f"{safe_name(artist)} - {safe_name(title)}"
    return target.exists() and any(target.glob("*.txt"))


def main() -> int:
    if not INCOMING.is_dir():
        print(f"Not found: {INCOMING}", file=sys.stderr)
        return 1

    failures: list[tuple[str, str]] = []
    skipped: list[str] = []
    succeeded: list[str] = []

    for filename, artist, title in SONGS:
        audio_path = INCOMING / filename
        if not audio_path.exists():
            print(f"[SKIP] {filename}: file not found in {INCOMING}")
            skipped.append(filename)
            continue

        if already_done(artist, title):
            print(f"[SKIP] {artist} - {title}: already converted")
            skipped.append(filename)
            continue

        print(f"\n=== {artist} - {title} ({filename}) ===")
        cmd = [
            sys.executable,
            str(REPO_ROOT / "tools" / "make_chart.py"),
            "--audio", str(audio_path),
            "--artist", artist,
            "--title", title,
            "--ultrasinger-venv", str(ULTRASINGER_VENV),
            "--ultrasinger-root", str(ULTRASINGER_ROOT),
            "--output-dir", str(OUTPUT_DIR),
            "--language", "ru",
        ]
        result = subprocess.run(cmd)
        if result.returncode == 0:
            succeeded.append(filename)
        else:
            failures.append((filename, f"exit code {result.returncode}"))

    print("\n" + "=" * 60)
    print(f"Done: {len(succeeded)} succeeded, {len(skipped)} skipped, {len(failures)} failed")
    if failures:
        print("\nFailed:")
        for fname, reason in failures:
            print(f"  - {fname}: {reason}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
