# Dữ liệu của dự án

Dự án sử dụng bộ dữ liệu **PhoATIS** từ repository [JointIDSF của VinAI Research](https://github.com/VinAIResearch/JointIDSF).

Thư mục `data/PhoATIS/` được tải riêng về máy và không được đưa lên Git chung của nhóm. Vì vậy, sau khi clone hoặc pull project này, bạn cần tự tải dữ liệu PhoATIS theo hướng dẫn bên dưới để có dữ liệu chạy dự án.

## Cách lấy dữ liệu

Tải ZIP từ [repository JointIDSF](https://github.com/VinAIResearch/JointIDSF) và giải nén, hoặc clone repository về một thư mục riêng **ngoài project của nhóm**:

```bash
git clone https://github.com/VinAIResearch/JointIDSF.git
```

Trong repository vừa tải, tìm thư mục `PhoATIS/syllable-level/`. Tạo `data/PhoATIS/` trong project của nhóm rồi sao chép toàn bộ thư mục `syllable-level/` vào đó. Không cần sao chép toàn bộ mã nguồn JointIDSF. Nếu đã có dữ liệu đúng cấu trúc bên dưới thì không cần tải lại.

Cấu trúc hiện tại của project:

```text
data/
├── README.md
└── PhoATIS/
    └── syllable-level/
        ├── train/
        │   ├── seq.in
        │   ├── label
        │   └── seq.out
        ├── dev/
        │   ├── seq.in
        │   ├── label
        │   └── seq.out
        ├── test/
        │   ├── seq.in
        │   ├── label
        │   └── seq.out
        ├── intent_label.txt
        └── slot_label.txt
```

Đường dẫn đọc dữ liệu trong Python cần trỏ tới cấu trúc mới:

```python
DATA_DIR = PROJECT_ROOT / "data" / "PhoATIS" / "syllable-level"
```

## Các tệp cần dùng

Nguồn PhoATIS cung cấp hai phiên bản: `word-level` (tách từ) và `syllable-level` (mức âm tiết). Project hiện lưu và sử dụng phiên bản `syllable-level`, gồm các tập `train`, `dev`, `test`, trong đó:

| Tệp | Nội dung |
| --- | --- |
| `seq.in` | Câu đầu vào, mỗi dòng là một mẫu |
| `label` | Nhãn intent tương ứng với từng dòng trong `seq.in` |
| `seq.out` | Nhãn slot cho các token trong câu, dùng cho bài toán slot filling |

Với bài toán phân loại intent của project, sử dụng `seq.in` và `label`. Giữ đúng thứ tự dòng để câu và nhãn tương ứng với nhau, đồng thời thống nhất phiên bản dữ liệu giữa các thành viên trước khi huấn luyện và so sánh kết quả.

## Lưu ý khi làm việc với Git

Tệp `.gitignore` ở thư mục gốc đã cấu hình:

```gitignore
/data/*
!/data/README.md
```

Do đó, Git bỏ qua nội dung bên trong `data/`, ngoại trừ tệp hướng dẫn này. Khi push lên repository của nhóm, dữ liệu JointIDSF sẽ không được gửi kèm. Không dùng `git add -f` để đưa dữ liệu lên Git; mỗi thành viên tải trực tiếp từ nguồn bằng lệnh ở trên.

Theo README đi kèm JointIDSF, PhoATIS chỉ được sử dụng cho mục đích nghiên cứu hoặc giáo dục, không được phân phối lại toàn bộ hay một phần dữ liệu ở dạng gốc hoặc đã chỉnh sửa. Khi sử dụng dữ liệu để tạo ra kết quả công bố, cần trích dẫn bài báo **Intent Detection and Slot Filling for Vietnamese** (Mai Hoang Dao, Thinh Hung Truong, Dat Quoc Nguyen, INTERSPEECH 2021). Xem chi tiết tại [README gốc của JointIDSF](https://github.com/VinAIResearch/JointIDSF#dataset).
