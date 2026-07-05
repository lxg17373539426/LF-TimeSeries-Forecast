import csv
import re
import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_PATH = os.path.join(ROOT, "dataset", "ChatTime-1-Finetune-100K.csv")
OUTPUT_PATH = os.path.join(ROOT, "dataset", "ChatTime-1-Finetune-Prediction-51K.csv")

PREDICTION_MARKER = "time series prediction"
RESPONSE_MARKER = "### Response:"


def is_prediction_sample(text):
    if PREDICTION_MARKER not in text:
        return False
    idx = text.find(RESPONSE_MARKER)
    if idx < 0:
        return False
    response = text[idx + len(RESPONSE_MARKER):].strip()
    return response.startswith("###")


def main():
    if not os.path.isfile(INPUT_PATH):
        print(f"Input not found: {INPUT_PATH}")
        sys.exit(1)

    total = 0
    kept = 0
    with open(INPUT_PATH, "r", encoding="utf-8") as fin:
        reader = csv.DictReader(fin)
        fieldnames = reader.fieldnames
        with open(OUTPUT_PATH, "w", encoding="utf-8", newline="") as fout:
            writer = csv.DictWriter(fout, fieldnames=fieldnames)
            writer.writeheader()
            for row in reader:
                total += 1
                text = row.get("text", "")
                if is_prediction_sample(text):
                    writer.writerow(row)
                    kept += 1
                if total % 10000 == 0:
                    print(f"Processed {total}, kept {kept}")

    print(f"\nDone. Total: {total}, Kept (prediction): {kept} ({kept/total*100:.1f}%)")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
