# Đồ án Xử lý tiếng nói

| Chức năng | Cách làm | Kết quả |
|---|---|---|
| **Nhận dạng tiếng nói tiếng Việt** (bắt buộc) | HMM-GMM, tự huấn luyện bằng CMU SphinxTrain, giải mã bằng PocketSphinx | Đúng 86,0% câu lệnh, WER 7,7% |
| **Nhận dạng câu nói tự do** | Mạng nơ-ron Zipformer có sẵn | Đọc được câu bất kỳ |
| **Tổng hợp tiếng nói** (bắt buộc) | Cao độ + hệ số LPC, bộ LPC tự viết | WER 2,9% với giọng tự nhiên |
| **Phân loại âm thanh động vật và nhiễu** (làm thêm) | Log-mel, MFCC, đặc trưng phổ + SVM | Đúng 73,9% trên 32 lớp; đúng nhóm 92,7% |

Mô hình tự huấn luyện nằm sẵn trong `models/`. Hai mô hình có sẵn (nhận dạng câu tự do, ngữ điệu giọng đọc) được tải về một lần, khoảng 95 MB.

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

Sau khi cập nhật mã nguồn (`git pull`), chạy lại hai lệnh `pip install` và `python -m xltn.pretrained`, rồi khởi động lại `uvicorn`.

Chạy bằng dòng lệnh:

```bash
python -m xltn.asr.speech ghi_am.wav         # câu tự do
python -m xltn.asr.recognize ghi_am.wav      # 15 lệnh, mô hình HMM
python -m xltn.tts.natural "Xin chào các bạn" -o chao.wav
python -m xltn.tts.synthesize "Bạn nhận được 1.500.000đ" -o doc.wav
python -m xltn.tts.vocoder vao.wav ra.wav --pitch 1.3 --speed 0.9
python -m xltn.sound.classify tieng_cho.wav
python -m pytest
```

## Cấu trúc

```
xltn/
  vietnamese.py     tách âm tiết thành âm vị và thanh điệu, đọc số
  audio.py          đọc/ghi WAV, đổi tần số lấy mẫu, cắt khoảng lặng
  pretrained.py     tải hai mô hình có sẵn
  asr/recognize.py  nhận dạng 15 lệnh bằng HMM tự huấn luyện
  asr/speech.py     nhận dạng câu tự do bằng mạng nơ-ron
  tts/natural.py    giọng tự nhiên, dựng bằng pitch + LPC
  tts/pitch.py      đo F0 bằng tự tương quan, đường nét sáu thanh
  tts/lpc.py        Levinson-Durbin, nguồn kích thích, bộ lọc 1/A(z)
  tts/phonemes.py   quy tắc âm vị -> formant -> hệ số LPC
  sound/            phân loại âm thanh
  web/              FastAPI và giao diện
scripts/train_asr.sh   huấn luyện mô hình HMM
models/  results/  tests/
```

## Nhận dạng tiếng nói

Chưa tìm thấy mô hình tiếng Việt làm sẵn cho Sphinx, nên mô hình được huấn luyện từ đầu:

- **Dữ liệu:** [VSC_FU](https://github.com/VSC-FU2019/VSC_FU), 15 lệnh nhà thông minh, khoảng 290 mã người nói. Đưa về 8 kHz vì phần lớn được thu ở tần số này.
- **Chia tập:** theo mã người nói, 80% huấn luyện, 10% dev, 10% kiểm tra. 8 bản ghi trùng giữa hai mã người nói bị bỏ cả hai bản để không lộ dữ liệu.
- **Đặc trưng:** 13 MFCC cùng delta và delta-delta.
- **Mô hình:** HMM 3 trạng thái cho mỗi âm vị theo ngữ cảnh, 16 Gauss mỗi trạng thái. Thanh điệu gắn vào nguyên âm, ví dụ `bật` là `B AA6 T_C`.
- **Từ chối:** tín hiệu được giải mã thêm một lần theo kiểu ghép từ tự do. Nếu hai kết quả khác nhau nhiều thì coi như không nhận ra lệnh.

Kết quả trên tập kiểm tra (515 câu, xem `results/asr.json`):

| Chỉ số | Giá trị |
|---|---|
| Đúng cả câu lệnh | 86,0% |
| WER theo văn phạm lệnh | 7,7% |
| WER khi ghép từ tự do | 25,4% |
| Tiếng nói bị từ chối | 9,7% |
| Đúng cả câu và không bị từ chối | 80,6% |
| Âm thanh không phải tiếng nói bị nhận nhầm thành lệnh | 7,0% của 200 đoạn |

Phần lớn lỗi là nhầm **bật** với **tắt**: hai từ chỉ khác âm đầu, độ mở nguyên âm và thanh điệu, trong khi MFCC không chứa cao độ. Hướng cải tiến là thêm F0 vào đặc trưng.

Mô hình HMM chỉ nhận **15 lệnh** (từ vựng 16 âm tiết). Muốn HMM nhận câu tự do cần huấn luyện với bộ dữ liệu lớn hơn, ví dụ VIVOS.

### Câu nói tự do

`xltn/asr/speech.py` dùng [Zipformer-30M](https://huggingface.co/hynt/Zipformer-30M-RNNT-6000h), mạng nơ-ron **do người khác huấn luyện sẵn**. Khi báo cáo cần nói rõ đây không phải mô hình của đồ án. Web hiện kết quả của cả hai mô hình. Zipformer yếu với lệnh rất ngắn, còn HMM mạnh ở đúng phần đó: trên 220 câu lệnh của tập dev, Zipformer đúng 72%, HMM đúng 78% (đã tính câu bị từ chối).

### Huấn luyện lại

Cần Linux, macOS hoặc WSL, có `git`, `cmake`, `gcc`, `perl`.

```bash
git clone --depth 1 https://github.com/VSC-FU2019/VSC_FU data/VSC_FU
scripts/train_asr.sh data/VSC_FU
python -m xltn.asr.evaluate build/asr
```

## Tổng hợp tiếng nói

Mô hình nguồn - bộ lọc:

```
s[n] = G·e[n] − a₁·s[n−1] − … − aₚ·s[n−p]
```

- **Cao độ** quyết định nguồn `e[n]`: chuỗi xung cách nhau một chu kỳ F0 cho âm hữu thanh, nhiễu trắng cho âm vô thanh, và trộn cả hai theo từng dải tần cho âm nằm giữa. Sáu thanh điệu là sáu đường F0.
- **Hệ số LPC** `a₁…aₚ` là hình dạng khoang miệng, lấy từ một trong ba nguồn:
  - *Tự nhiên* (mặc định trên web): mạng nơ-ron VITS (Piper, giọng VAIS-1000, có sẵn) đọc câu mẫu, chương trình đo F0, độ hữu thanh của 5 dải tần, độ lợi và LPC của từng khung 5 ms, rồi dựng lại toàn bộ âm thanh từ các tham số đó.
  - *Quy tắc*: không dùng mô hình nào. Mỗi formant là một cặp cực của bộ lọc, nhân lại ra `A(z)`. Đọc được mọi âm tiết nhưng giọng máy và khó nghe hơn nhiều.
  - *Giọng thật*: phân tích bản ghi bằng Levinson-Durbin.

Để dùng giọng của mình, thu từng âm tiết **không dấu thanh** vào một thư mục, ví dụ `voices/toi/chao.wav`, `voices/toi/ban.wav`, rồi:

```bash
python -m xltn.tts.synthesize "Chào bạn" --voice voices/toi -o chao.wav
```

Một tệp `chao.wav` dùng được cho *chào, cháo, chảo*, vì thanh điệu do cao độ tạo ra. Âm tiết chưa thu sẽ dùng quy tắc.

Đo bằng chính bộ nhận dạng ở trên (`python -m xltn.tts.evaluate build/asr`):

| Đầu vào | Nhận đúng |
|---|---|
| Bản ghi gốc | 84,9% |
| Dựng lại từ pitch + LPC | 85,2% |
| Đọc 15 lệnh bằng quy tắc, giọng nam / nữ | 12/15 và 12/15 |

Bản ghi gốc ở đây thấp hơn bảng trên một chút vì được đổi tần số lấy mẫu lên 16 kHz rồi về lại 8 kHz. Quy tắc phát âm đã được chỉnh dựa trên 15 lệnh này với một mô hình nhận dạng trước đó, nên con số 12/15 có thể lạc quan.

Tỷ lệ từ sai trên 8 câu tự do, nghe bằng Zipformer:

| Giọng | WER |
|---|---|
| Tự nhiên (pitch + LPC) | 2,9% |
| Mạng nơ-ron gốc, chưa qua LPC | 4,9% |
| Quy tắc, nam / nữ | 34,0% / 35,0% |

Tám câu là ít, nên chênh lệch giữa hai dòng đầu không có ý nghĩa. Báo cáo nên có thêm điểm do người nghe chấm.

## Phân loại âm thanh động vật và nhiễu

- **Dữ liệu:** [ESC-50](https://github.com/karolpiczak/ESC-50), 32 trong 50 lớp, mỗi lớp 40 đoạn 5 giây.
- **Động vật (12):** chó, mèo, chim hót, quạ, gà trống, gà mái, bò, lợn, cừu, ếch, côn trùng bay, dế.
- **Nhiễu (20):** mưa, gió, sấm, sóng biển, động cơ, còi xe, còi hú, tàu hỏa, trực thăng, máy bay, cưa máy, máy hút bụi, máy giặt, chuông báo thức, vỡ kính, pháo hoa, gõ cửa, gõ bàn phím, trẻ khóc, bước chân.
- **Đánh giá:** kiểm định chéo 5 phần theo cách chia gốc của ESC-50.

"Âm thanh nhiễu" ở đây là *phân loại* tiếng ồn, không phải *lọc* tiếng ồn khỏi tiếng nói.

Lớp tốt nhất là vỡ kính (92,5%), chó, gà trống, bò (90%). Yếu nhất là trực thăng (30%), máy giặt (37,5%) và côn trùng bay (47,5%). Mô hình luôn chọn một trong 32 lớp, kể cả khi âm thanh không thuộc lớp nào. Riêng lời nói được web báo là "Tiếng người nói" khi Zipformer nghe ra ít nhất 3 từ khác nhau; câu ngắn hơn vẫn có thể bị xếp nhầm.

```bash
git clone --depth 1 https://github.com/karolpiczak/ESC-50 data/ESC-50
python -m xltn.sound.train data/ESC-50
```

## Giấy phép dữ liệu

- Giọng VAIS-1000: CC BY 4.0, cần ghi nguồn. Zipformer-30M: xem trang của mô hình trước khi dùng thương mại.
- ESC-50: CC BY-NC 3.0, chỉ dùng phi thương mại. `models/sound/features.npz` được trích từ bộ này.
- VSC_FU: kho gốc không ghi giấy phép. Nên hỏi tác giả trước khi công khai repo này vì `models/asr` được huấn luyện từ đó.
