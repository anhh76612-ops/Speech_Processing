# Đồ án Xử lý tiếng nói

| Chức năng | Cách làm | Kết quả |
|---|---|---|
| **Nhận dạng tiếng nói tiếng Việt** (bắt buộc) | HMM-GMM từ vựng mở, tự huấn luyện bằng CMU SphinxTrain, giải mã bằng PocketSphinx | Đúng 93,2% câu lệnh; câu tự do còn yếu, sai 60,7% từ |
| **Tổng hợp tiếng nói** (bắt buộc) | Cao độ + hệ số LPC do mô hình tự huấn luyện dự đoán, bộ tổng hợp LPC tự viết | Máy nghe sai 8,9% từ |
| **Phân loại âm thanh động vật và nhiễu** (làm thêm) | SVM trên đặc trưng phổ, ghép với CNN học từ đầu | Đúng 81,8% trên 32 lớp; đúng nhóm 96,6% |
| Mạng có sẵn để đối chiếu | Zipformer (nhận dạng), Piper VAIS-1000 (giọng đọc) | Không phải mô hình của đồ án |

Mô hình tự huấn luyện nằm sẵn trong `models/`. Zipformer, Piper và [YAMNet ONNX](https://huggingface.co/zeropointnine/yamnet-onnx) được tải một lần vào `models/pretrained/` (khoảng 111 MB).

## Cài đặt và chạy

Cần Python 3.11 trở lên.

```powershell
# Windows
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m xltn.pretrained
uvicorn xltn.web.app:app --port 8000
```

Trên Linux hoặc macOS, thay dòng kích hoạt bằng `source .venv/bin/activate`.
Mở <http://localhost:8000> để ghi âm hoặc chọn tệp. Web đọc được WAV, MP3, M4A, AAC, OGG, FLAC, WebM, kể cả khi tệp mang sai đuôi.

Sau khi cập nhật mã nguồn (`git pull`), chạy lại `pip install -r requirements.txt` rồi khởi động lại `uvicorn`.

```bash
python -m xltn.asr.recognize ghi_am.wav             # câu tự do, HMM tự huấn luyện
python -m xltn.asr.recognize ghi_am.wav --commands  # chỉ các lệnh trong config.toml
python -m xltn.asr.speech ghi_am.wav                # Zipformer, để đối chiếu
python -m xltn.tts.synthesize "Bạn nhận được 1.500.000đ" -o doc.wav --pitch 0.9
python -m xltn.tts.vocoder vao.wav ra.wav --pitch 1.3 --speed 0.9
python -m xltn.sound.classify tieng_cho.wav
python -m pytest
```

## Giá trị nào nằm ở đâu

- **Chọn bằng tay:** tất cả ở `config.toml`: bộ lệnh, tên lớp âm thanh, tần số lấy mẫu, cỡ mô hình, giới hạn của web. Thêm lệnh bằng cách sửa `phrases`, không phải huấn luyện lại, nhưng lệnh mới kém chính xác hơn (xem phần nhận dạng).
- **Học hoặc dò từ dữ liệu:** ở `models/`: HMM, mô hình ngôn ngữ, tham số giải mã, ngưỡng từ chối, tham số SVM, trọng số ghép, mạng của giọng đọc.
- **Vẫn nằm trong mã nguồn:** luật chính tả tiếng Việt (âm đầu, vần, dấu thanh, cách đọc số) trong `vietnamese.py`. Đây là quy tắc của ngôn ngữ, không phải giá trị được chỉnh cho đẹp kết quả.

## Cấu trúc

```
config.toml          mọi giá trị chọn bằng tay
xltn/
  vietnamese.py      tách âm tiết thành âm vị và thanh điệu, đọc số
  audio.py           đọc/ghi âm thanh, đổi tần số lấy mẫu, cắt khoảng lặng
  pitch.py           đo F0 bằng tương quan chéo và quy hoạch động
  asr/features.py    MFCC, log F0 và độ hữu thanh
  asr/corpus.py      chuẩn bị dữ liệu, nhân bản giả lập nhiều người nói
  asr/language_model.py  mô hình ngôn ngữ trigram Kneser-Ney
  asr/recognize.py   giải mã câu tự do và lệnh
  asr/align.py       căn thời gian âm vị
  tts/lpc.py         Levinson-Durbin, nguồn kích thích, bộ lọc 1/A(z)
  tts/lsf.py         đổi hệ số LPC sang tần số phổ vạch và ngược lại
  tts/voice.py       mô hình giọng đọc: âm vị -> tham số
  sound/             phân loại âm thanh
  web/app.py         API bằng FastAPI
  web/index.html     khuôn trang cho máy tính và điện thoại, lấy từ thiết kế Stitch
  web/static/        app.js (ghi âm, bản ghi, gọi API), bubbles.js (bong bóng xà phòng),
                     cards.js (thẻ và dây cắm), guide.js (hướng dẫn), tooltip.js, texts.js (lời giải thích),
                     theme.js (sáng tối), audio.js, CSS và phông
scripts/train_asr.sh huấn luyện HMM
models/  results/  tests/
```

## Giao diện web

Chọn **Tự động** (`/`) để gửi một tệp qua `POST /api/analyze` (multipart, trường `file`). YAMNet quét cửa sổ 0,96 giây, bước 0,48 giây. Mỗi sự kiện có mốc đầu và cuối ước lượng, điểm cao nhất và có thể chồng lên sự kiện khác. Các ngưỡng trong `xltn/sound/yamnet.py` đang ở mức thử nghiệm. Khi phát hiện chim, máy chủ phân tích đoạn tương ứng ở 32 kHz. Phân tích hô hấp cần người dùng chọn.

Chuyển sang **Tổng quát** (`/?mode=general`), **Chim** (`/?mode=bird`) hoặc **Hô hấp** (`/?mode=respiratory`) để chạy riêng trên toàn bản ghi. Trình duyệt giữ kết quả từng chế độ trong phiên hiện tại.

- **Hai khuôn:** từ 768 px trở lên dùng khuôn máy tính, hẹp hơn dùng khuôn điện thoại. Kiểu dáng nằm ở `desktop.css` và `phone.css`; phần thêm ngoài thiết kế ở `app.css`.
- **Bong bóng:** viền là tổng các dao động hình sin quanh hình tròn. Bán kính nền được tính lại mỗi khung hình để diện tích luôn bằng diện tích ban đầu. Khi vỡ, màng rách từ điểm chạm sang phía đối diện và bắn ra giọt nước. Trình duyệt không có WebGL thì bong bóng vẽ bằng CSS.
- **Dây cắm:** cắm thẻ Đổi giọng thì bản ghi được phát lại theo cao độ và tốc độ trên thẻ. Khi thu âm, trình duyệt được yêu cầu giữ tiếng môi trường cho cả bốn chế độ.
- **Giọng tạo từ văn bản:** gõ vào dòng phía trên thẻ dấu cộng, hoặc sửa chữ của một bản ghi, rồi bấm nghe thì có bản ghi mới. Xoá hết chữ của bản ghi thì nội dung gốc hiện mờ, bấm Tab để điền lại.
- **Hướng dẫn:** mỗi thẻ và nút Home được giải thích một lần, nút lâu chưa dùng được nhắc lại. Trình duyệt nhớ những gì đã xem; chọn "Xem lại hướng dẫn" trong danh sách chức năng để chạy lại từ đầu.
- **Phần trăm trong chế độ Tổng quát:** giọng nói là phần thời gian có tiếng động mà Zipformer nghe ra lời; phần còn lại chia cho nhiễu và động vật theo xác suất của bộ phân loại.
- **Không cần mạng:** phông chữ (Cormorant Garamond, Mulish, Instrument Sans, Source Code Pro theo giấy phép OFL; Material Symbols theo Apache 2.0) nằm sẵn trong `static/fonts`.

Chỉ khi đổi lớp Tailwind trong `index.html` hoặc `app.js` mới cần dựng lại `tailwind.css`:

```bash
cd xltn/web
npm install --no-save tailwindcss@3.4.17 @tailwindcss/forms @tailwindcss/container-queries
npx tailwindcss -o static/tailwind.css --minify
```

## Nhận dạng tiếng nói

- **Dữ liệu:** [FLEURS](https://huggingface.co/datasets/google/fleurs) tiếng Việt (câu tự do, 9 giờ huấn luyện) và [VSC_FU](https://github.com/VSC-FU2019/VSC_FU) (15 lệnh, khoảng 290 mã người nói). VSC_FU được chia theo mã người nói: 80% huấn luyện, 10% dev, 10% kiểm tra.
- **Nhân bản dữ liệu:** 74% câu huấn luyện của FLEURS là giọng nữ, còn tập dev và kiểm tra toàn giọng nam. Mỗi câu được chép thêm 2 bản có trục tần số co giãn 0,8 đến 1,2 lần và có nhiễu nền, tổng cộng 28,6 giờ.
- **Đặc trưng:** 13 MFCC, log F0 và độ hữu thanh, cùng delta và delta-delta, rồi rút về 32 chiều bằng LDA + MLLT. F0 giúp phân biệt thanh điệu, thứ mà MFCC không mang.
- **Mô hình âm học:** HMM 3 trạng thái cho mỗi âm vị theo ngữ cảnh, 1.500 trạng thái dùng chung, 16 Gauss mỗi trạng thái. Thanh điệu gắn vào nguyên âm, ví dụ `bật` là `B AA6 T_C`.
- **Mô hình ngôn ngữ:** trigram Kneser-Ney học từ 1 triệu câu báo, từ vựng 5.075 âm tiết.
- **Lệnh:** cùng một HMM, nhưng giới hạn theo danh sách `phrases` trong `config.toml`. Lệnh bị từ chối khi câu tự do nghe được khác xa lệnh đó.

Tham số giải mã được dò trên tập dev; tập kiểm tra chỉ dùng để chấm (`results/asr_test.json`).

| Chỉ số trên tập kiểm tra | Bản cũ | Bản này |
|---|---|---|
| Đúng cả câu lệnh (515 câu) | 86,0% | **93,2%** |
| Đúng và không bị từ chối | 80,6% | **86,2%** |
| Tiếng ồn bị nhận nhầm thành lệnh (200 đoạn) | 7,0% | 7,5% |
| Lời nói khác bị nhận nhầm thành lệnh | chưa đo | 0,6% |
| WER câu tự do (857 câu) | không làm được | 60,7% |

Ngưỡng từ chối được dò lại một lần sau khi lần chấm đầu cho thấy tiếng ồn bị nhận nhầm 22,5%. Các đoạn ồn dùng để dò không trùng các đoạn dùng để chấm.

**Điểm yếu lớn nhất là câu tự do của người lạ.** Trên câu nằm trong dữ liệu học, mô hình lần đầu chỉ sai 21% từ, nên nguyên nhân chính là có quá ít người nói trong dữ liệu huấn luyện chứ không phải bộ giải mã. Zipformer chỉ sai 6,1% từ trên 100 câu của tập này vì được người khác huấn luyện bằng khoảng 6.000 giờ. Muốn HMM tốt hơn, cách hiệu quả nhất là thêm dữ liệu nhiều người nói, ví dụ VIVOS (65 người, 15 giờ).

**Lệnh mới cũng còn yếu.** Thử 10 lệnh chưa từng huấn luyện, do hai giọng tổng hợp đọc: 13/20 lần chọn đúng lệnh, nhưng chỉ 3/20 lần qua được bước từ chối. Con số 93,2% chỉ đúng cho 15 lệnh có trong dữ liệu.

### Huấn luyện lại

Cần Linux, macOS hoặc WSL, có `git`, `cmake`, `gcc`, `perl`.

```bash
python -m xltn.asr.corpus --fleurs data/fleurs/vi_vn --vsc data/VSC_FU --out build/asr
python -m xltn.asr.language_model thu_muc_bai_bao
scripts/train_asr.sh build/asr
python -m xltn.asr.evaluate build/asr --others data/ESC-50/audio --tune
python -m xltn.asr.evaluate build/asr --others data/ESC-50/audio
```

## Tổng hợp tiếng nói

```
s[n] = G·e[n] − a₁·s[n−1] − … − aₚ·s[n−p]
```

1. Văn bản được đổi thành âm vị và thanh điệu.
2. Mô hình tự huấn luyện dự đoán thời lượng từng âm vị, rồi F0, độ hữu thanh của 5 dải tần, độ lợi `G` và 18 tần số phổ vạch (LSF) cho mỗi khung. LSF đổi được qua lại với hệ số LPC và luôn cho bộ lọc ổn định.
3. Bộ tổng hợp tự viết tạo nguồn `e[n]`: xung theo chu kỳ F0 cho âm hữu thanh, nhiễu trắng cho âm vô thanh, trộn theo từng dải tần. Nguồn đi qua bộ lọc `1/A(z)`.

Mô hình học từ 1.874 câu đã căn thời gian bằng chính HMM ở trên. **Giọng mẫu là mô hình có sẵn Piper VAIS-1000 đọc, không phải người thật thu âm.** Báo cáo cần nói rõ điểm này. Thay các tệp `.wav` trong `build/tts/wav` bằng bản thu của bạn, đọc đúng `sentences.txt`, là học được giọng bạn.

Tỷ lệ từ sai khi Zipformer nghe 100 câu FLEURS không có trong dữ liệu học (`results/tts.json`):

| Âm thanh | WER |
|---|---|
| Bản thu của người thật | 6,1% |
| Bản thu đó, dựng lại từ pitch + LPC | 7,9% |
| **Giọng tự huấn luyện (pitch + LPC)** | **8,9%** |
| Mạng có sẵn, dựng lại bằng pitch + LPC | 6,4% |
| Mạng có sẵn, chưa qua LPC | 6,4% |
| Giọng quy tắc của bản cũ, nam / nữ | 53,7% / 45,1% |

Đây là phép đo bằng máy về độ dễ hiểu, không đo độ tự nhiên. Báo cáo nên có thêm điểm do người nghe chấm.

```bash
pip install -r requirements-train.txt
python -m xltn.tts.corpus thu_muc_bai_bao --out build/tts
python -m xltn.tts.train build/tts
python -m xltn.tts.evaluate build/asr
```

## Phân loại âm thanh động vật và nhiễu

- **Dữ liệu:** [ESC-50](https://github.com/karolpiczak/ESC-50), học đủ 50 lớp, mỗi lớp 40 đoạn 5 giây. 12 lớp động vật và 38 lớp nhiễu được đặt tên trong `config.toml`; lớp nào không có tên ở đó thì khi gặp sẽ báo "âm thanh khác".
- **Mô hình:** SVM trên đặc trưng phổ và MFCC, ghép với CNN học từ đầu trên phổ log-mel.
- **Đánh giá:** kiểm định chéo 5 phần theo cách chia gốc. Tham số SVM, trọng số ghép và ngưỡng từ chối đều dò trên các phần khác phần đang chấm. Bản cũ chọn tham số trên chính các phần đó nên số của nó hơi lạc quan.

Trên cả 50 lớp, SVM + CNN đúng 80,9%. Bảng dưới đo khi mới đặt tên 32 lớp:

| Trên 32 lớp động vật và nhiễu | Đúng loại | Đúng nhóm |
|---|---|---|
| Bản cũ (SVM) | 73,9% | 92,7% |
| SVM, đánh giá lại chặt hơn | 73,4% | 92,4% |
| CNN | 79,8% | 95,4% |
| **SVM + CNN** | **81,8%** | **96,6%** |

Xác suất cao nhất dưới 0,4 thì web chỉ báo "có thể là". Nhiễu lẫn trong lời nói được xét trên những đoạn không có lời.

"Âm thanh nhiễu" ở đây là *phân loại* tiếng ồn, không phải *lọc* tiếng ồn khỏi tiếng nói. Lớp yếu nhất vẫn là trực thăng (27,5%). Zipformer hay chép tiếng động thành một, hai từ, nên web coi là lời nói khi nghe ra từ 4 từ khác nhau; hai, ba từ mà bộ phân loại không chắc đó là tiếng khác; hoặc một từ khớp khẩu lệnh. Không phải lời nói thì web hiện hình của tiếng đó thay cho chữ. Thử với các đoạn chọn ngẫu nhiên, 99% đoạn ESC-50 không bị coi là lời nói và 94,5% khẩu lệnh VSC_FU được coi là lời nói. Con số đầu hơi lạc quan vì bộ phân loại đã học chính các đoạn đó.

```bash
python -m xltn.sound.train data/ESC-50
```

## Giấy phép dữ liệu

- FLEURS: CC BY 4.0, cần ghi nguồn. Giọng VAIS-1000: CC BY 4.0, cần ghi nguồn; giọng tự huấn luyện học theo giọng này.
- ESC-50: CC BY-NC 3.0, chỉ dùng phi thương mại. `models/sound` được học từ bộ này.
- Hình của các loại tiếng: [Fluent Emoji](https://github.com/microsoft/fluentui-emoji), giấy phép MIT (`static/sounds/LICENSE`); quạ, bước chân, cưa máy, máy hút bụi và máy giặt được sửa hoặc vẽ thêm.
- VSC_FU: kho gốc không ghi giấy phép. Nên hỏi tác giả trước khi công khai repo này vì `models/asr` có học từ đó.
- [VNTC](https://github.com/duyvuleo/VNTC) (bài báo cho mô hình ngôn ngữ): bản quyền thuộc các báo. Repo chỉ chứa thống kê tần suất từ, không chứa bài viết.
- Zipformer-30M: xem trang của mô hình trước khi dùng thương mại.
