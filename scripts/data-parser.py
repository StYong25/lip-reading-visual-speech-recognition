"""
data_parser.py
- Parse GRID .align files and map each video to a 6-token grammar sequence.
- Build speaker-aware train/val/test splits (70/15/15).
- Output: CSV manifest rows with columns: video_path, align_path, speaker_id, split, tokens_json
"""

import os
import re
import json
import csv
import random
from collections import defaultdict
from pathlib import Path

GRID_ROOT = r"C:\fyp\dataset\raw"
OUT_MANIFEST = r"C:\fyp\dataset\raw\grid_manifest.csv"
SEED = 1337

# Grammar vocab (explicit sets)
COMMANDS = ["bin", "lay", "place", "set"]
COLORS = ["blue", "green", "red", "white"]
PREPOSITIONS = ["at", "by", "in", "with"]
LETTERS = [chr(c) for c in range(ord('A'), ord('Z')+1) if chr(c) != 'W']  # exclude 'W' per spec
DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
ADVERBS = ["again", "now", "please", "soon"]



#normalize tokens
def normalize_word(w):
    return w.strip().lower()

def parse_align_file(align_path):
    """
    Parse .align file, return token sequence (Command, Color, Preposition, Letter, Digit, Adverb)
    The GRID .align contains lines with start_time + end_time + word.
    This function extracts tokens in order and maps to our grammar by position.
    """

    tokens = []
    with open(align_path, "r", encoding  = "utf-8") as f:  
        for line in f: 
            parts = line.strip().split()
            if len(parts) ==0:
                continue
            if parts[2].lower() in {"sil", "sp", "spn"}:
                continue #skip silence and short pauses

            word = normalize_word(parts[2])
            tokens.append(word)
        # Reject malformed alignments instead of silently truncating or padding labels.
        return tokens if len(tokens) == 6 else []

def speaker_from_filename(path_str):
    p = Path(path_str)
    # Prefer immediate parent folder if it matches the pattern ^s\d+$
    parent = p.parent.name
    if re.fullmatch(r"[sS]\d{1,3}", parent):
        return parent.lower()   # preserves any zero-padding like "s01"
    # Otherwise search for a full path segment matching sNN (avoids matching substrings like "session10")
    m = re.search(r"(?:[\\/]|^)([sS]\d{1,3})(?:[\\/]|$)", path_str)
    if m:
        return m.group(1).lower()
    return "unknown"

def find_align_path(video_path):
    p = Path(video_path)
    base = p.stem

    candidates = []
    direct_parent = p.parent
    candidates.extend([
        direct_parent / f"{base}.align",
        direct_parent / f"{base}.ALIGN",
    ])

    for ancestor in p.parents:
        if ancestor.name.lower() == "video":
            align_dir = ancestor.parent / "align"
            candidates.extend([
                align_dir / f"{base}.align",
                align_dir / f"{base}.ALIGN",
            ])
        elif ancestor.name.lower() == "align":
            candidates.extend([
                ancestor / f"{base}.align",
                ancestor / f"{base}.ALIGN",
            ])

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None

def is_valid_seq(seq):
    vocabularies = [
        set(COMMANDS),
        set(COLORS),
        set(PREPOSITIONS),
        {letter.lower() for letter in LETTERS},
        set(DIGITS),
        set(ADVERBS),
    ]
    return len(seq) == 6 and all(token in vocabulary for token, vocabulary in zip(seq, vocabularies))

def build_manifest(grid_root=GRID_ROOT, out_csv = OUT_MANIFEST, seed=SEED):
    records = []
    for root, _, files in os.walk(grid_root):
        for f in files: 
            if f.lower().endswith(".mpg"):
                vpath = os.path.join(root, f)
                align_path = find_align_path(vpath)
                if align_path is None:
                    continue  # skip if no align file found
                seq = parse_align_file(align_path)
                if not is_valid_seq(seq):
                    continue  # skip invalid sequences
                speaker = speaker_from_filename(vpath)
                records.append({
                    "video_path": vpath,
                    "align_path": align_path,
                    "speaker_id": speaker,
                    "tokens_json": json.dumps(seq)
                })
    
    #Group by speaker for split speakers
    rnd = random.Random(seed)
    speakers = sorted({r["speaker_id"] for r in records})
    rnd.shuffle(speakers)
    n = len(speakers)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)
    train_s = set(speakers[:n_train])
    val_s = set(speakers[n_train:n_train+n_val])
    test_s = set(speakers[n_train+n_val:])

    # Assign split per-record
    for r in records:
        if r["speaker_id"] in train_s:
            r["split"] = "train"
        elif r["speaker_id"] in val_s:
            r["split"] = "val"
        else:
            r["split"] = "test"

    # Save manifest CSV
    fieldnames = ["video_path", "align_path", "speaker_id", "split", "tokens_json"]
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as csvf:
        w = csv.DictWriter(csvf, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            w.writerow(r)

    print(f"Wrote manifest {out_csv} with {len(records)} entries. Speakers: {n} (train {len(train_s)}, val {len(val_s)}, test {len(test_s)})")
    return out_csv

if __name__ == "__main__":
    build_manifest()
