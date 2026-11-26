
from pathlib import Path
from collections import Counter
import sys

# Project root:
# vietnamese-intent-classification/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Đường dẫn đến PhoATIS
DATA_DIR = PROJECT_ROOT / "data" / "PhoATIS" / "syllable-level"


def load_dataset(split):
    """
    Đọc văn bản và nhãn intent cho một tập dữ liệu.

    split: train, dev hoặc test
    """
    split_dir = DATA_DIR / split

    with open(split_dir / "seq.in", encoding="utf-8") as f:
        sentences = f.read().splitlines()

    with open(split_dir / "label", encoding="utf-8") as f:
        labels = f.read().splitlines()

    if len(sentences) != len(labels):
        raise ValueError(
            f"{split}: Số câu và số nhãn không bằng nhau!"
        )

    return sentences, labels


def main():
    # 1. Đọc dữ liệu
    train_x, train_y = load_dataset("train")
    dev_x, dev_y = load_dataset("dev")
    test_x, test_y = load_dataset("test")

    # 2. Thống kê số lượng mẫu
    print("=== DATASET STATISTICS ===")
    print(f"Train: {len(train_x)}")
    print(f"Dev:   {len(dev_x)}")
    print(f"Test:  {len(test_x)}")

    # 3. Số lượng nhãn intent
    print("\n=== INTENT LABELS ===")
    print(f"Train: {len(set(train_y))}")
    print(f"Dev:   {len(set(dev_y))}")
    print(f"Test:  {len(set(test_y))}")

    # 4. In ví dụ
    print("\n=== FIRST 5 SAMPLES ===")
    for i in range(min(5, len(train_x))):
        print(f"\nSentence: {train_x[i]}")
        print(f"Intent:   {train_y[i]}")

    # 5. Phân bố nhãn train
    print("\n=== TRAIN LABEL DISTRIBUTION ===")
    label_counts = Counter(train_y)

    for label, count in label_counts.most_common():
        print(f"{label:30s}: {count}")

    # 6. Kiểm tra nhãn chưa xuất hiện ở train
    train_labels = set(train_y)

    print("\n=== UNSEEN LABELS ===")
    print("Dev:", sorted(set(dev_y) - train_labels))
    print("Test:", sorted(set(test_y) - train_labels))


if __name__ == "__main__":
    # Hỗ trợ in tiếng Việt cả khi đầu ra terminal Windows dùng mã hóa khác.
    sys.stdout.reconfigure(encoding="utf-8")
    main()
