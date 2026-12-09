# Lab 03: Nghiên cứu Học máy và Ứng dụng Thực tế

*(Machine Learning – Lab 03: Machine Learning Research and Practical Application)*

---

## 1. Mô tả đồ án

Mục tiêu chính của đồ án là giúp sinh viên hiểu cách các phương pháp học máy được phát triển, cài đặt, đánh giá và áp dụng vào bài toán thực tế. Mỗi nhóm sẽ chọn một chủ đề học máy và một bài báo nghiên cứu khoa học có phản biện (peer-reviewed) liên quan, phân tích phương pháp đề xuất, và tự cài đặt hoặc tái lập các thành phần cốt lõi của phương pháp đó.

Sinh viên phải chứng minh mình **hiểu rõ mã nguồn làm gì và hiệu năng mô hình được đánh giá như thế nào**, thay vì chỉ chạy lại mã nguồn có sẵn. Sau khi hoàn thành phần nghiên cứu và cài đặt, mỗi nhóm phải chọn **một trong hai hướng** sau:
- **Hướng 1:** Xây dựng một ứng dụng thực tế (Practical Application)
- **Hướng 2:** Đề xuất và đánh giá thực nghiệm một cải tiến cho mô hình đang nghiên cứu (Model Improvement)

Đồ án nhấn mạnh vào kỹ năng đọc tài liệu kỹ thuật, cài đặt mô hình, đánh giá thực nghiệm công bằng, tư duy phản biện và giải thích dựa trên bằng chứng.

---

## 2. Chuẩn đầu ra (Learning Outcomes)

Sau khi hoàn thành đồ án này, sinh viên có thể:

- **LO1.** Xác định được một bài toán học máy phù hợp và nhận diện thiết lập học (learning setting) tương ứng (hỗ trợ G1.1).
- **LO2.** Giải thích được các thành phần chính của một phương pháp học, bao gồm đầu vào, đầu ra và hàm mục tiêu huấn luyện nếu có (hỗ trợ G1.2 cho các phương pháp học có giám sát).
- **LO3.** Phân biệt được tập huấn luyện (training), tập kiểm định (validation) và tập kiểm tra (testing), đồng thời giải thích vai trò của chúng trong việc đánh giá khả năng tổng quát hóa của mô hình (hỗ trợ G2.3).
- **LO4.** Giải thích, cài đặt và trình diễn được một mô hình học máy bằng ngôn ngữ lập trình bậc cao như Python (G3.1).
- **LO5.** Đánh giá kết quả thực nghiệm, so sánh các giải pháp hoặc mô hình, và đề xuất cải tiến hợp lý có bằng chứng chứng minh (G4.1).
- **LO6.** Đọc hiểu và tóm tắt được các tài liệu kỹ thuật về học máy bằng tiếng Anh (G5.1).

---

## 3. Yêu cầu đồ án

### 3.1. Lựa chọn chủ đề và bài báo nghiên cứu
Mỗi nhóm phải:
1. Chọn một bài toán học máy được định nghĩa rõ ràng, ví dụ: phân loại ảnh, hồi quy, phát hiện bất thường, phân cụm, xử lý ngôn ngữ tự nhiên hoặc hệ gợi ý. Giải thích lý do học máy phù hợp và xác định thiết lập học.
2. Chọn **1 bài báo nghiên cứu có phản biện** liên quan đến bài toán đã chọn.
3. Chọn bài báo được công bố tại hội nghị xếp hạng **A\*, A, B hoặc C** theo **CORE**, hoặc tại tạp chí uy tín có thể kiểm tra thứ hạng qua **SCImago Journal Rankings**.
4. Cung cấp đầy đủ: tên bài báo, tác giả, năm xuất bản, nơi công bố (venue), DOI hoặc URL, và lý do ngắn gọn khi chọn bài báo này.

### 3.2. Phân tích bài báo nghiên cứu
Mỗi nhóm phải phân tích bài báo đã chọn và trình bày các nội dung sau:
1. **Bài toán và phương pháp đề xuất:** Định nghĩa bài toán và mô tả ý tưởng chính của giải pháp đề xuất, bao gồm điểm khác biệt so với các hướng tiếp cận hiện có.
2. **Công trình liên quan (Related Work):** Tóm tắt các nghiên cứu trước có liên quan và các phương pháp được dùng làm đối chứng trong bài báo.
3. **Mô hình và lý thuyết:** Giải thích các thuật toán nền tảng, kiến trúc mô hình, mục tiêu học (learning objective), các phương trình hoặc chiến lược huấn luyện quan trọng. Xác định rõ đầu vào và đầu ra kỳ vọng.
4. **Độ đo đánh giá (Evaluation Metrics):** Định nghĩa các độ đo được báo cáo trong bài báo, giải thích ý nghĩa và lý giải vì sao chúng phù hợp.
5. **Bộ dữ liệu và thực nghiệm:** Mô tả nguồn dữ liệu, kích thước, tiền xử lý, quy trình chia tập train/validation/test, siêu tham số (hyperparameters), và môi trường phần mềm/phần cứng được báo cáo.
6. **Kết quả và thảo luận:** Tóm tắt các phát hiện chính, so sánh với các phương pháp nền tảng (baseline), điểm mạnh, hạn chế và các vấn đề còn mở.

### 3.3. Hiểu mã nguồn, cài đặt và đánh giá
Mỗi nhóm phải cài đặt hoặc tái lập phương pháp đã chọn và thể hiện sự hiểu biết rõ ràng về mã nguồn, luồng thực thi và quy trình đánh giá:
1. **Cài đặt (Implementation):** Cài đặt hoặc tái lập thuật toán/mô hình chính bằng ngôn ngữ lập trình bậc cao (khuyến khích Python). Được phép dùng lại mã nguồn công khai hoặc trọng số tiền huấn luyện (pretrained weights) nếu trích dẫn đúng nguồn. Chấp nhận phiên bản cài đặt đơn giản hóa nếu giải thích rõ hạn chế và sự khác biệt so với bài báo.
2. **Hiểu mã nguồn (Code Understanding):** Giải thích các thành phần chính của mã nguồn, gồm:
   - Luồng thực thi tổng thể, các module, class và hàm quan trọng.
   - Tải dữ liệu, tiền xử lý và định dạng đầu vào/đầu ra.
   - Kiến trúc mô hình hoặc thuật toán và vai trò của các tham số chính.
   - Quy trình huấn luyện, tối ưu hóa và suy luận (inference) nếu có.
   - Cách tạo ra đầu ra trung gian và dự đoán cuối cùng.
3. **Đánh giá mô hình (Model Evaluation):** Giải thích và thực thi quy trình đánh giá phù hợp, gồm:
   - Mục đích của train/validation/test; cách chia dữ liệu và biện pháp tránh rò rỉ dữ liệu (data leakage).
   - Các độ đo đánh giá, cách tính hoặc cài đặt, và cách diễn giải giá trị.
   - Cách so sánh dự đoán với nhãn, mục tiêu hoặc thông tin tham chiếu khác (khi áp dụng).
   - Báo cáo kết quả định lượng và các ví dụ minh họa tiêu biểu. Phân tích điểm mạnh, điểm yếu và các lỗi quan sát được của mô hình.
4. **Tái lập và đánh giá bổ sung (Reproduction and Additional Evaluation):**
   - Tái lập ít nhất một kết quả thực nghiệm chính hoặc chạy một đánh giá tương đương khi không thể tái lập toàn bộ.
   - **Bắt buộc đánh giá mô hình trên ít nhất một bộ dữ liệu phù hợp khác với bộ dữ liệu trong bài báo gốc**, giải thích nguồn, cách chuẩn bị dữ liệu và các điều chỉnh mô hình cần thiết. Khi so sánh kết quả giữa các bộ dữ liệu hoặc quy trình khác nhau, phải nêu rõ rằng chúng không tương đương trực tiếp.
5. **Khả năng tái lập và trình diễn (Reproducibility and Demonstration):** Ghi chép đầy đủ framework phần mềm, thư viện phụ thuộc, siêu tham số, random seed (nếu có), môi trường tính toán và hướng dẫn chạy. Mỗi nhóm phải tự chạy được mã nguồn và giải thích cách tạo ra kết quả đánh giá. Chỉ chạy code mà không hiểu không đáp ứng yêu cầu này.

### 3.4. Ứng dụng thực tế hoặc Cải tiến mô hình
Sau khi hoàn thành Mục 3.1–3.3, mỗi nhóm phải chọn **chính xác một** trong hai hướng sau và chứng minh đóng góp nguyên bản có ý nghĩa. Cả hai hướng đều yêu cầu đánh giá, phân tích phản biện và kết luận có cơ sở.

#### Lựa chọn 1: Ứng dụng thực tế (Practical Application)
Phát triển một ứng dụng hoạt động được sử dụng mô hình học máy đã nghiên cứu để giải quyết một bài toán thực tế. Một giao diện cơ bản chỉ để gọi mô hình là **chưa đủ** để tính là đóng góp.
1. **Bài toán thực tế:** Xác định vấn đề cụ thể, mô tả đối tượng người dùng và giải thích giá trị thực tiễn.
2. **Giải pháp hiện có:** Khảo sát các ứng dụng hoặc quy trình hiện có liên quan và chỉ ra hạn chế cụ thể hoặc nhu cầu chưa được đáp ứng.
3. **Ứng dụng đề xuất:** Xây dựng ứng dụng hoàn chỉnh có giao diện người dùng hoặc bản demo tương tác; nhận đầu vào thực tế từ người dùng, chạy mô hình và hiển thị kết quả thực.
4. **Cải tiến có ý nghĩa:** Chứng minh ứng dụng cải thiện hơn giải pháp hiện có ở ít nhất một khía cạnh (độ chính xác, tốc độ, chi phí, khả năng tiếp cận, chức năng hoặc tính dễ dùng). Phân biệt rõ phần đóng góp mới với phần dùng lại.
5. **Đánh giá và bằng chứng:** Định nghĩa tiêu chí phù hợp và thu thập bằng chứng cho cải tiến đã nêu (thời gian phản hồi đo được, tỉ lệ hoàn thành tác vụ, độ đo mô hình hoặc phản hồi người dùng có cấu trúc). Tuyên bố cải tiến không có bằng chứng sẽ không được chấp nhận.
6. **Thảo luận:** Phân tích tính hữu dụng thực tế, hạn chế, các trường hợp ứng dụng có thể thất bại và hướng phát triển tiếp theo.

#### Lựa chọn 2: Cải tiến mô hình (Model Improvement)
Đề xuất, cài đặt và đánh giá thực nghiệm một cải tiến cho mô hình học máy hoặc quy trình học đang nghiên cứu.
1. **Xác định vấn đề:** Chỉ ra một hạn chế dựa trên bài báo nghiên cứu, phân tích mã nguồn hoặc kết quả thực nghiệm tái lập.
2. **Cải tiến đề xuất:** Giải thích giả thuyết và cơ sở lý luận đằng sau thay đổi ở tiền xử lý, trích xuất đặc trưng, kiến trúc, chiến lược huấn luyện, siêu tham số, điều chuẩn (regularization) hoặc thành phần liên quan khác.
3. **Cài đặt:** Mô tả và cài đặt các thay đổi, phân biệt rõ phiên bản gốc và phiên bản cải tiến.
4. **So sánh thực nghiệm:** Đánh giá phương pháp gốc và phương pháp cải tiến trên cùng cách chia dữ liệu, độ đo và điều kiện thực nghiệm nhất quán. Bao gồm baseline và trình bày so sánh định lượng bằng bảng hoặc biểu đồ (nên chạy lặp lại nhiều lần để đánh giá độ biến thiên nếu khả thi).
5. **Kết quả và giải thích:** Đánh giá xem thay đổi giúp cải thiện, không tác động hay làm giảm hiệu năng. Phân tích nguyên nhân và đưa ra giải thích hợp lý dựa trên lập luận lý thuyết, ví dụ hoặc bằng chứng thực nghiệm; tránh kết luận thiếu căn cứ.
6. **Hạn chế và hướng phát triển:** Thảo luận sự đánh đổi (trade-offs), điểm yếu còn tồn tại và các thực nghiệm tiếp theo để kiểm chứng phát hiện.

> **Lưu ý quan trọng:** Với cả hai lựa chọn, đóng góp riêng của nhóm phải được thể hiện rõ ràng. Với Lựa chọn 2, một cải tiến không tăng điểm số vẫn được công nhận nếu thực nghiệm công bằng, ghi chép đầy đủ và giải thích phản biện chặt chẽ (không bắt buộc phải tăng số liệu, nhưng bắt buộc phân tích nghiêm túc).

---

## 4. Quy cách nộp bài (Submission Format)

- Mỗi nhóm cử **1 đại diện** nộp bài.
- Bài nộp là một file nén đặt tên theo mẫu `[Group-ID].zip` (Ví dụ: `[Group01].zip`, `[Group02].zip`), bao gồm:
  - **Thư mục chứa mã nguồn hoặc link GitHub:** Trong đó file `README.md` phải có hướng dẫn cài đặt và chạy mã nguồn rõ ràng.
  - **Video demo đồ án (tối đa 30 phút)** theo đúng hướng đã chọn:
    - *Lựa chọn 1 – Ứng dụng thực tế:* Trình diễn ứng dụng đang chạy, các chức năng và điểm cải tiến so với giải pháp hiện có.
    - *Lựa chọn 2 – Cải tiến mô hình:* Trình bày cải tiến đề xuất, minh họa phần cài đặt, so sánh kết quả thực nghiệm và giải thích phát hiện.
  - **Báo cáo cuối kỳ (định dạng PDF)** theo **IEEE Conference template** (đính kèm trên trang Moodle), gồm đầy đủ các mục:
    1. Abstract
    2. Introduction
    3. Related Work
    4. Proposed Model/Method
    5. Experimental Setup
    6. Results and Discussion / Application
    7. Conclusion
    8. References
- Nếu bộ dữ liệu quá lớn, có thể tải lên máy chủ ngoài như Google Drive và nộp link công khai (phải truy cập được ít nhất **2 năm**). File mã nguồn và báo cáo vẫn phải nộp trên Moodle.
- **Nếu link dữ liệu hoặc mã nguồn không truy cập được, nhóm sẽ bị trừ 50% tổng số điểm.**

---

## 5. Thang điểm đánh giá (Assessment Rubric)

Đồ án được đánh giá dựa trên mức độ hiểu bài báo nghiên cứu, cài đặt, đánh giá thực nghiệm và phân tích phản biện.
Điểm tối đa chính thức là **100 điểm**, có thể cộng thêm tối đa **10 điểm thưởng** cho cải tiến mô hình được chứng minh rõ ràng.

| STT | Tiêu chí đánh giá | Điểm |
|---|---|---:|
| 1 | Hiểu bài báo nghiên cứu (Research Paper Understanding) | 40 |
| 2 | Cài đặt và đánh giá (Implementation and Evaluation) | 20 |
| 3 | Phân tích thực nghiệm và thảo luận (Experimental Analysis and Discussion) | 40 |
| | **Tổng cộng** | **100** |
| | **Điểm thưởng: Cải tiến mô hình (Bonus: Model Improvement)** | **+10** |

- **Tiêu chí điểm thưởng:** Cộng tối đa 10 điểm cho nhóm đề xuất và cài đặt được một cải tiến có ý nghĩa cho mô hình gốc, đồng thời chứng minh được lợi ích đo lường được thông qua so sánh thực nghiệm công bằng. Chỉ chỉnh sửa tham số mô hình hoặc tuyên bố cải tiến mà không có bằng chứng thực nghiệm sẽ không được tính điểm thưởng.

### Lưu ý quan trọng
- Chỉ chạy thành công mã nguồn có sẵn mà không hiểu phương pháp là **không đủ** để đạt điểm tối đa.
- **Đánh giá trên một bộ dữ liệu mới là bắt buộc.**
- Phân tích thực nghiệm phải được chứng minh bằng kết quả định lượng và giải thích rõ ràng.
- Điểm tối đa chính thức là **100 điểm**, cộng tối đa **10 điểm thưởng**.

---

## 6. Thông tin liên hệ
Mọi thắc mắc hoặc vấn đề phát sinh trong quá trình thực hiện đồ án, vui lòng gửi email về: **vntan.work@gmail.com**.
