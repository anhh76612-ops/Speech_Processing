// Lời giải thích trên giao diện, theo selector của nút hoặc thẻ.

/** Tooltip khi trỏ vào. Nút nào không có ở đây thì dùng nhãn aria-label của nó. */
export const TIPS = {
  "#theme-toggle-btn": "Đổi nền sáng / tối",
  "#mic-button": "Bấm để ghi âm, bấm lần nữa để dừng",
  "#upload-audio-btn": "Chọn tệp âm thanh có sẵn trên máy",
  "#open-records-btn": "Mở lại trang bản ghi",
  "#back-home-btn": "Về trang chính",
  "#feature-menu-btn": "Bấm cho bong bóng nổ để mở danh sách chức năng",
  "#prev-record-btn": "Bản ghi trước",
  "#next-record-btn": "Bản ghi tiếp theo",
  "#big-plus-btn": "Ghi âm một bản mới",
  "#mode-text-btn": "Xem nội dung dạng chữ",
  "#mode-wave-btn": "Xem dạng sóng, kéo để tua",
  "#quick-tts-btn": "Đọc văn bản trong ô thành tiếng",
  "#share-record-btn": "Chia sẻ hoặc tải về",
  "#record-list-btn": "Mở danh sách bản ghi",
  "#record-list-close": "Đóng danh sách",
  "#restore-btn": "Lấy lại nội dung gốc của bản ghi",
  "#tab-recorded": "Bản ghi từ micro và tệp tải lên",
  "#tab-spoken": "Giọng đọc máy tạo từ văn bản",
  "#guide-btn": "Chạy lại hướng dẫn từ đầu",
  "#pitch-slider": "Kéo để giọng trầm hơn hoặc cao hơn",
  "#speed-slider": "Kéo để đọc chậm hơn hoặc nhanh hơn",
  ".card-plugin-btn": "Kéo giắc vào bản ghi để cắm, bấm để cắm hoặc rút",
  '.liquid-bubble[data-target-card="asr"]': "Chuyển tiếng nói thành chữ",
  '.liquid-bubble[data-target-card="sound"]': "Nghe xem là giọng nói, nhiễu hay động vật",
  ".liquid-bubble[data-new-text]": "Gõ chữ để máy đọc thành tiếng",
  '.liquid-bubble[data-target-card="tts"]:not([data-new-text])': "Đổi cao độ và tốc độ của giọng",
  'a[href="#detail-asr"]': "Cắm thẻ Nhận dạng vào bản ghi",
  'a[href="#detail-sound"]': "Cắm thẻ Phân loại âm thanh vào bản ghi",
  'a[href="#detail-tts"]': "Cắm thẻ Tổng hợp & Đổi giọng vào bản ghi",
  '[data-share-action="link"]': "Chép địa chỉ trang này",
  '[data-share-action="audio"]': "Tải bản đang nghe về máy",
  '[data-share-action="text"]': "Tải nội dung chữ về máy",
  '[data-share-action="copy"]': "Chép nội dung chữ",
};

/** Giải thích từng thẻ ở lần đầu bấm vào. */
export const CARDS = {
  asr: ["Nhận dạng tiếng nói", "Biến lời nói trong bản ghi thành chữ. Thẻ còn cho biết mô hình HMM tự huấn luyện nghe ra gì, và câu đó có khớp một trong 15 khẩu lệnh không."],
  sound: ["Phân loại âm thanh", "Cho biết bản ghi có bao nhiêu phần là giọng nói, nhiễu nền và tiếng động vật. Cắm thẻ này trước khi ghi thì micro giữ nguyên tạp âm để phân loại."],
  tts: ["Tổng hợp & Đổi giọng", "Kéo Cao độ và Tốc độ để đổi giọng của bản ghi, rồi bấm nút nghe. Nút có hai mũi tên đổi giọng đọc khi tạo tiếng từ văn bản."],
};

/** Hướng dẫn ở lần đầu mở trang bản ghi. */
export const PLUG = ["Cắm thẻ vào bản ghi", "Kéo giắc này thả lên bản ghi ở giữa, đèn sáng là đã cắm. Kéo ra chỗ khác để rút. Bấm nhanh vào giắc cũng cắm hoặc rút được."];
export const HOME = ["Về trang chính", "Bấm vào đây để về trang chính. Bản ghi vẫn còn đó, bấm nút thư mục là quay lại."];

/** Nút lâu chưa dùng thì được nhắc bằng bong bóng suy nghĩ. */
export const HINTS = {
  "#quick-play-btn": "Bấm để nghe bản ghi này",
  "#quick-tts-btn": "Cho máy đọc to chữ trong ô thử xem",
  "#mode-wave-btn": "Xem sóng âm rồi kéo để tua",
  "#share-record-btn": "Tải tệp .wav hoặc chép nội dung ở đây",
  "#record-list-btn": "Mọi bản ghi đều nằm trong danh sách này",
  "#voice-btn": "Có hai giọng đọc, bấm để đổi",
  "#feature-menu-btn": "Bấm nổ bong bóng để mở danh sách chức năng",
  "#next-record-btn": "Bấm để xem bản ghi khác hoặc thêm bản mới",
  "#upload-audio-btn": "Có sẵn tệp âm thanh thì tải lên đây",
  "#theme-toggle-btn": "Thử đổi sang nền khác xem",
  "#open-records-btn": "Các bản ghi của bạn ở trong này",
};
