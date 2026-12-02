# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Lã Thái Minh
- **MSSV:** 2A202603756
- **Link repo và commit code đã chạy:** `https://github.com/minh17023/K5-L3B-Track3-Day18-LaThaiMinh-2A202603756-MemorySystems4Agent` (base commit `fab9df1`, kèm phần triển khai hoàn chỉnh trong workspace hiện tại)
- **Môi trường thực tế:** Windows 11, Python 3.14.7 (`.venv` cài đặt từ `lab/config/requirements.txt`: `pytest==8.4.2`, `tabulate==0.9.0`, `python-dotenv==1.0.1`)
- **Lệnh kiểm chứng và tái hiện:**
  ```powershell
  .venv\Scripts\python.exe lab/tools/check_frozen.py
  .venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/autograder -q
  .venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/student -q
  .venv\Scripts\python.exe lab/src/benchmark.py
  ```

## Thiết kế CP1–CP3

Hệ thống bộ nhớ được tách thành 3 lớp độc lập trong `lab/src/memory_store.py`, `lab/src/agent_baseline.py` và `lab/src/agent_advanced.py`:

1. **Estimator dùng chung (`estimate_tokens`)**: Chuẩn hóa bỏ khoảng trắng thừa, trả `0` nếu chuỗi rỗng, và ước lượng `(len(stripped) + 3) // 4` (~4 ký tự/token) cho chuỗi có nội dung. Cả `BaselineAgent`, `AdvancedAgent` và `CompactMemoryManager` đều dùng chung hàm này.
2. **Lớp Persistent Profile (`UserProfileStore`)**:
   - `path_for(user_id)` kiểm tra và từ chối bằng `ValueError` các `user_id` rỗng hoặc chứa ký tự thoát đường dẫn (`..`, `/`, `\`, `:`, `\x00`), đồng thời kiểm tra `is_relative_to(root_dir.resolve())`. Mỗi user hợp lệ được ánh xạ tới thư mục riêng `profiles/<user_id>/User.md`.
   - Hỗ trợ `read_text`, `write_text`, `edit_text` (thay đúng 1 lần xuất hiện đầu tiên, trả `False` nếu không tìm thấy), `file_size`, `read_facts` và `upsert_facts` lưu dưới dạng Markdown `- **key**: value`.
3. **Trích xuất fact, xử lý correction và nhiễu (`extract_profile_updates`)**:
   - Tách câu bằng `split_sentences()`, bỏ qua các câu hỏi (`?` hoặc mẫu câu hỏi recall).
   - Xử lý **correction**: với nơi ở (`_extract_location`), dùng `find_known_locations()` nhưng loại bỏ địa danh đứng sau phủ định (`không còn ở`, `không ở`, `từ ... sang`, `nhắc lại`) và chọn địa danh khẳng định cuối cùng. Với nghề nghiệp (`_extract_profession`), tách theo mệnh đề và bỏ qua mệnh đề chứa `không còn làm`, `đừng nói`.
   - Lọc **nhiễu**: bỏ qua địa điểm đi họp (`chỉ là nơi đi họp`, `bay ra họp`, `ví dụ cũ`) và câu đùa (`chỉ là câu đùa`, `đùa`).
4. **Lớp Compact Memory (`CompactMemoryManager`, `summarize_messages`)**:
   - Lưu lịch sử theo từng `thread_id` (`messages`, `summary`, `compactions`).
   - Khi `estimate_tokens(summary) + sum(estimate_tokens(m['content'])) > threshold_tokens` và `len(messages) > keep_messages`, giữ lại đúng `keep_messages` tin nhắn gần nhất, chuyển phần cũ (cộng dồn với `summary` trước đó để không mất fact sớm) qua `summarize_messages()`, và tăng `compactions` thêm `1`.
5. **Đối chứng Baseline vs Advanced**:
   - `BaselineAgent`: chỉ giữ `SessionState` theo `thread_id` trên RAM, không tạo `User.md`, quên hoàn toàn khi đổi sang `thread_id` mới.
   - `AdvancedAgent`: thực hiện tuần tự trích xuất fact → `upsert_facts` vào `User.md` → `append` user message vào `CompactMemoryManager` → đo prompt (`User.md` + `summary` + `recent`) → sinh câu trả lời từ hồ sơ bền vững → `append` assistant reply → cập nhật `thread_tokens` và `thread_prompt_tokens`.

## Hai bảng benchmark CP4

Kết quả trích từ lần chạy thật lưu tại `lab/results/benchmark.txt`:

### Standard Benchmark (`lab/raw-data/conversations.json`)
| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3359 | 15189 | 0.0000 | 1.00 | 0 | 0 |
| Advanced | 3156 | 23516 | 1.0000 | 5.00 | 449 | 0 |

### Long-Context Stress Benchmark (`lab/raw-data/advanced_long_context.json`)
| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2720 | 22546 | 0.0000 | 1.00 | 0 | 0 |
| Advanced | 2824 | 8766 | 1.0000 | 5.00 | 305 | 11 |

- **Chuẩn hóa recall (`recall_points`)**: chuẩn hóa Unicode NFC + `casefold()` cho cả `answer` và từng chuỗi trong `expected_contains`. Đủ tất cả = `1.0`, có ít nhất 1 = `0.5`, không có hoặc `expected` rỗng = `0.0`.
- **Công thức `heuristic_quality` (thang 0–5)**:
  $$\text{quality} = \min\Big(5.0,\; 3.5 \times \text{recall\_points} + (\text{1.0 nếu } |\text{answer}| \ge 12 \text{ else } 0.5) + (\text{0.5 nếu không rơi vào mẫu từ chối thiếu thông tin})\Big)$$
  Nếu `answer` rỗng trả về `0.0`. Giới hạn: đây là heuristic kiểm chứng luồng offline theo từ khóa và độ dài, không đánh giá ngữ nghĩa tự nhiên như LLM judge thật.
- **Phạm vi phép đo và tính lặp lại**: Mỗi suite dùng `tempfile.TemporaryDirectory()` riêng biệt cho Baseline và Advanced; sau mỗi conversation, từng câu recall chạy trên một `thread_id` mới hoàn toàn và được cộng vào cả `Agent tokens only`, `Prompt tokens processed` và `Compactions`. Chạy `benchmark.py` hai lần liên tiếp cho kết quả giống hệt nhau.

## Phân tích và test CP5

1. **Recall qua instance mới**: Do `AdvancedAgent` ghi fact vào `state/profiles/<user_id>/User.md` trên đĩa, khi khởi tạo lại `AdvancedAgent` mới từ cùng `state_dir` và hỏi trên thread mới, agent đọc lại `User.md` nên đạt recall `1.0000` (so với `0.0000` ở Baseline).
2. **Tại sao Advanced tốn prompt token hơn ở hội thoại ngắn (Standard)**: Ở `conversations.json`, mỗi conversation chỉ có 10 lượt ngắn nên chưa vượt ngưỡng `compact_threshold_tokens = 600` (`Compactions = 0`). Trong khi đó, Advanced phải cộng thêm phần `User.md` vào prompt ở mọi lượt (kể cả các lượt recall), khiến `Prompt tokens processed` là `23516` so với `15189` của Baseline.
3. **Tác động của Compact ở thread dài (Stress)**: Ở `advanced_long_context.json` (16 lượt dài), Baseline giữ toàn bộ lịch sử nên `Prompt tokens processed` phình lên `22546`. Advanced kích hoạt `11` lần compact, chỉ giữ `4` tin nhắn gần nhất kèm `summary` ngắn gọn, giúp giảm `Prompt tokens processed` xuống còn `8766` (giảm ~61.1%).
4. **Rủi ro và giới hạn**:
   - `Memory growth`: file `User.md` tăng kích thước theo số lượng fact (449 bytes ở Standard, 305 bytes ở Stress). Nếu lưu nguyên văn quá nhiều sở thích/ghi chú mà không hợp nhất, chi phí inject mỗi lượt sẽ tăng dần.
   - `Summary / Profile giữ sai fact`: Nếu rule trích xuất bỏ sót mẫu câu đính chính mới hoặc `summarize_messages` cắt mất fact cũ khi nén lặp nhiều lần, agent có thể trả lời sai dù vẫn đạt điểm recall chuỗi nếu lỡ giữ cả giá trị cũ lẫn mới.
   - `Giới hạn so khớp chuỗi`: `recall_points` chỉ kiểm tra chuỗi con xuất hiện trong response; một câu trả lời liệt kê cả thông tin cũ lẫn mới vẫn có thể qua bài kiểm tra chuỗi nếu không có test phủ định kèm theo.

### Test cá nhân và lỗi đã phát hiện

Bốn test trong `lab/tests/student/test_agents.py` (chạy bằng `tmp_path`, `force_offline=True`) kiểm tra:
1. `test_user_markdown_read_write_edit`: tạo, đọc, sửa đúng 1 lần, trả `False` khi không thấy chuỗi, và cô lập giữa 2 user.
2. `test_compact_trigger`: kích hoạt compact khi vượt ngưỡng, giữ đúng 2 message gần nhất và summary không rỗng.
3. `test_cross_session_recall`: đối chứng Baseline quên ở thread mới, còn Advanced (kể cả sau khi tạo instance mới) nhớ đúng fact đã đính chính và không lặp fact cũ.
4. `test_compact_reduces_prompt_load_on_long_thread`: kiểm chứng trên 20 lượt dài rằng `compaction_count > 0` và `prompt_token_usage` của Advanced nhỏ hơn Baseline.

**Lỗi đã tìm thấy và sửa trong quá trình kiểm thử**: Khi chạy `cp2 or cp3` lần đầu, 2 test fail vì (1) regex `_extract_profession` không khớp dấu chấm cuối câu ở `"Mình làm backend engineer."`, và (2) `_offline_response` thiếu từ khóa `"nơi mình"` / `"đang sống"` cho câu hỏi `"Tên mình và nơi mình đang sống là gì?"`. Sau khi sửa regex cho phép `[.,;!?]|$` và bổ sung từ khóa nhận diện câu hỏi nơi ở, toàn bộ 27/27 autograder tests và 4/4 student tests đều pass (log lưu tại `lab/results/pytest-core.txt` và `lab/results/pytest-student.txt`).

## Bonus và tự đánh giá

- **Bonus (B1–B3):** Không thực hiện (chỉ hoàn thiện đầy đủ 100 điểm phần bắt buộc offline).
- **Tự đánh giá theo Rubric:** C1–C10 đạt đầy đủ yêu cầu (`100/100` phần bắt buộc; `0/10` bonus).

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI sử dụng:** Trợ lý AI Antigravity hỗ trợ đọc hiểu cấu trúc repo, gợi ý thiết kế regex trích xuất tiếng Việt, kiểm tra edge-case của `CompactMemoryManager` và rà soát công thức benchmark. Toàn bộ code, test và benchmark đã được chạy kiểm chứng trực tiếp trên máy cá nhân.
- **Tài liệu tham khảo:** Các tài liệu hướng dẫn trong `docs/` (`contracts.md`, `CHECKPOINTS.md`, `RUBRIC.md`, `student_guide.md`, `SUBMISSION.md`) và `lab/src/vi_text.py`.
- **Khó khăn:** Thiết kế rule trích xuất tiếng Việt sao cho xử lý đúng câu đính chính (`không còn ở X, chuyển sang Y`) và loại bỏ nhiễu (`chỉ là nơi đi họp`, `chỉ là câu đùa`) mà không phụ thuộc cứng vào một câu chữ duy nhất.
