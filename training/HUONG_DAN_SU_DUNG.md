# Hướng dẫn sử dụng: huấn luyện SNAG trên Vast

> Ghi chú lưu trữ cho quy trình Vast nội bộ trước đây. Nếu chạy mã nguồn hiện tại, xem [hướng dẫn tái lập](../REPRODUCIBILITY.md) để biết đúng biến thể mặc định, số seed và thư mục kết quả. Không cần thông tin đăng nhập W&B của nhóm.

## 1. Phạm vi và kết quả kiểm tra

Mỗi bạn dùng **một Vast instance riêng**, có **một GPU RTX 4090** và ảnh hệ thống **CUDA 12.8 development**. Bốn nhiệm vụ trong bảng là phần nhóm bạn phụ trách. Chỉ chọn nhiệm vụ được giao; không chạy nhiệm vụ khác để tránh tốn GPU.

| Nhiệm vụ | Tên lệnh `--task` | Seed bắt buộc | Số mẫu train / val / test đã kiểm tra | Lần kiểm định đầu dự kiến |
| --- | --- | --- | --- | --- |
| Random | `random` | 42, 2025, 2026 | 11152 / 1239 / 3097 cho từng seed | update 1394 |
| East → West | `e_to_w` | 42 | 8324 / 925 / 6240 | update 1041 |
| West → East | `w_to_e` | 42 | 5616 / 624 / 9249 | update 702 |
| Colorado → các bang khác | `colorado` | 42 | 971 / 108 / 14410 | update 122 |

**Random chạy bằng một lệnh**, tuần tự ba seed 42 → 2025 → 2026, với ba lượt W&B riêng và một tệp tổng hợp mean / độ lệch chuẩn. Không bỏ bớt seed. Các nhiệm vụ còn lại chạy seed 42. Số mẫu trên được tính từ `archive.zip` đã cung cấp: các tập không rỗng, không trùng tile và E→W / W→E / Colorado không rò rỉ bang giữa nguồn và đích. Thuật toán chia Random gốc bỏ lại một tile vì làm tròn tỷ lệ bằng phần nguyên; tile đó không vào train, val hay test. Chương trình sẽ đo lại từ dữ liệu trên Vast; giá trị nó in ra là giá trị quyết định.

Đã kiểm tra mã Python bằng 23 phép thử CPU cho objective, lịch, execution, lệnh chạy nhiệm vụ và identity, đồng thời kiểm tra cả tám notebook có cú pháp hợp lệ. **Chưa thể xác nhận CUDA/MMCV và thời gian chạy trên từng instance của bạn**. `preflight.py`, kiểm tra gradient, tiny overfit và phép thử VRAM thực tế sẽ tự chạy trước vòng huấn luyện chính; nếu thất bại, không tiếp tục huấn luyện.

Mã nguồn nằm trong thư mục `training/` của kho GitHub riêng. Mỗi bạn tải mã về **Windows**, rồi chuyển riêng thư mục `training/` lên Vast cùng với dữ liệu. Không cần đăng nhập GitHub hoặc tạo khóa GitHub trên Vast. Tệp `archive.zip` trong hướng dẫn là **dữ liệu TreeFinder gốc**, không phải mã nguồn.

## 2. Chuẩn bị các tệp trên máy Windows trước khi thuê GPU

Trước khi mở Vast, mỗi bạn cần chuẩn bị những mục sau trên **máy Windows của chính mình**:

| Tệp hoặc quyền truy cập | Nơi lưu gợi ý | Cần để làm gì |
| --- | --- | --- |
| `archive.zip` chứa dữ liệu TreeFinder gốc | `C:\Users\TEN_MAY\Documents\archive.zip` | Tải lên Vast bằng SFTP; **không** giải nén trên Windows và **không** đưa vào Git. Bản dữ liệu đã kiểm tra có dung lượng 1.965.923.052 byte, hai tệp CSV và 15.489 ảnh TIFF. |
| `snag-team.env` do chủ dự án gửi riêng | `C:\Users\TEN_MAY\Downloads\snag-team.env` | Cấu hình W&B chung, gồm `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT`, `WANDB_RUN_PREFIX`. Giữ riêng tư, không gửi lên Git. |
| Cặp khóa SSH Vast `vast_snag` và `vast_snag.pub` | `C:\Users\TEN_MAY\.ssh\` | Tự tạo bằng lệnh ở mục 3. Tệp `.pub` là khóa công khai để thêm vào instance; tệp không có `.pub` là khóa riêng, chỉ giữ trên máy cá nhân. |
| Thư mục mã `training` | Tải từ kho GitHub riêng và giải nén vào một thư mục trên Windows | Chỉ thư mục này được tải lên Vast; không cần GitHub API key hoặc khóa GitHub trên Vast. |
| Quyền truy cập kho GitHub riêng | Tài khoản GitHub của từng bạn | Đăng nhập trên trình duyệt Windows để tải mã nguồn về máy cá nhân. |

Để lấy mã **trước khi thuê GPU**, trên trình duyệt Windows đăng nhập tài khoản đã được cấp quyền, mở [kho GitHub của nhóm](https://github.com/ImLTK/SNAG---Spectral-NIR-Adapter-for-Generalizable-dead-tree-segmentation), chọn **Code → Download ZIP**, rồi dùng **Extract All**. Đây chỉ là cách lấy mã về Windows; sau khi giải nén, chỉ tải thư mục con `training` lên Vast, không tải ZIP mã nguồn. Kiểm tra trong thư mục này có `run_assignment.py` và `setup_4090.sh`.

Thay `TEN_MAY` bằng tên thư mục người dùng Windows thực tế. Nếu chưa có `archive.zip`, tệp W&B chung, thư mục `training` hoặc quyền GitHub, nhận đủ từ chủ dự án trước khi bắt đầu thuê GPU để tránh mất phí chờ.

Nguồn dữ liệu tham khảo: [TreeFinder trên Kaggle](https://www.kaggle.com/datasets/zhihaow/tree-finder). Hướng dẫn tải lên dùng bản `archive.zip` đã kiểm tra; nếu tải lại dữ liệu, xác nhận cấu trúc với chủ dự án trước khi chạy.

## 3. Trên máy Windows: tạo khóa kết nối Vast

Mở **PowerShell trên máy của bạn**. Tạo khóa nếu chưa có:

```powershell
$VastKey = "$env:USERPROFILE\.ssh\vast_snag"
New-Item -ItemType Directory -Force "$env:USERPROFILE\.ssh" | Out-Null
if (!(Test-Path -LiteralPath $VastKey)) { ssh-keygen -t ed25519 -f $VastKey -C "vast-snag" }
Get-Content -LiteralPath "$VastKey.pub" | Set-Clipboard
```

Dòng cuối sao chép **khóa công khai**. Khi dùng **tài khoản Vast của team**, không thêm được khóa SSH mới ở trang Keys chung. Hãy **thuê instance trước**. Khi instance chạy, tại thẻ của nó bấm biểu tượng chìa khóa **Add/remove SSH keys**, rồi dán toàn bộ khóa công khai vừa sao chép vào ô **New SSH key for this instance only** để thêm vào instance (hoặc bật khóa đã có). Không gửi cho ai tệp `$VastKey` không có đuôi `.pub`.

Sau khi thêm khóa, trong cửa sổ đó xem mục **SSH Connect** và sao chép dòng **Direct SSH Connect**. Thay địa chỉ và cổng trong hai dòng sau bằng thông tin của **instance của chính bạn**; có thể dùng dòng **Proxy SSH Connect** nếu Direct không kết nối được. Không dùng địa chỉ của người khác hoặc địa chỉ cũ sau khi đổi instance.

```powershell
$VastHost = 'IP_TU_NUT_CONNECT'
$VastPort = 12345
ssh -i $VastKey -p $VastPort "root@$VastHost"
```

Khi thấy dấu nhắc Linux, gõ `exit` để quay về PowerShell trước khi tải dữ liệu. Nếu không kết nối được, kiểm tra lại trạng thái instance và lệnh Connect mới nhất.

## 4. Trên Windows: tải dữ liệu TreeFinder lên Vast

Đặt đường dẫn thực tế tới `archive.zip` trên máy của bạn. Ví dụ dưới đây dùng đường dẫn của chủ dự án; mỗi bạn cần thay nếu lưu ở vị trí khác.

```powershell
$DataZip = 'C:\Users\gdkie\Documents\archive.zip'
Test-Path -LiteralPath $DataZip
$DataSha = (Get-FileHash -LiteralPath $DataZip -Algorithm SHA256).Hash.ToLowerInvariant()
$DataSha
```

`Test-Path` phải in `True`. Lưu lại chuỗi SHA256 để so sánh với kết quả trên Vast. Mở SFTP trong **PowerShell**:

```powershell
sftp -B 131072 -R 64 -P $VastPort -i $VastKey "root@$VastHost"
```

Chỉ khi dấu nhắc hiện **`sftp>`**, gõ lệnh sau. Thay đường dẫn Windows nếu `$DataZip` của bạn khác ví dụ:

```text
put C:/Users/gdkie/Documents/archive.zip /workspace/archive.zip
bye
```

Nếu đường truyền đứt ở 1–99%, bạn sẽ thấy lại dấu nhắc **`PS>`**. Mở SFTP lại bằng lệnh trên, rồi tại **`sftp>`** tiếp tục từ phần đã tải:

```text
reput C:/Users/gdkie/Documents/archive.zip /workspace/archive.zip
bye
```

Nếu tệp ở Vast vẫn có kích thước 0 byte, dùng `put` thay cho `reput`. Không chạy `put` hoặc `reput` ở dấu nhắc `PS>`.

## 5. Trên Windows: tải mã từ GitHub rồi chuyển thư mục `training` lên Vast

Sau khi đã tải và giải nén mã ở mục 2, tại **PowerShell trên Windows** đặt `$TrainingDir` bằng đường dẫn thật tới thư mục `training`. Có thể mở thư mục đó trong File Explorer và dùng **Copy as path** để lấy đúng đường dẫn:

```powershell
$TrainingDir = 'C:\Users\TEN_MAY\Downloads\THU_MUC_DA_GIAI_NEN\training'
if (!(Test-Path -LiteralPath (Join-Path $TrainingDir 'run_assignment.py'))) { throw 'Sai đường dẫn training' }
if (!(Test-Path -LiteralPath (Join-Path $TrainingDir 'setup_4090.sh'))) { throw 'Thiếu setup_4090.sh' }
scp -r -i $VastKey -P $VastPort "$TrainingDir" "root@${VastHost}:/workspace/"
```

Hai lệnh kiểm tra sẽ dừng nếu chọn sai thư mục. Lệnh `scp -r` tải **nguyên thư mục** lên `/workspace/training`; không cần GitHub API key, khóa GitHub hoặc `git clone` trên Vast. Nếu kết nối đứt khi chép thư mục nhỏ này, chạy lại cùng lệnh `scp -r`.

Kết nối lại bằng PowerShell:

```powershell
ssh -i $VastKey -p $VastPort "root@$VastHost"
```

Các lệnh từ đây tới hết hướng dẫn chạy **trong terminal Linux trên Vast**. Trước tiên đọc hướng dẫn của ảnh Vast và kiểm tra máy cùng mã vừa tải:

```bash
cat /etc/vast-agents-guide.md
nvidia-smi
nvcc --version
df -h /workspace
test -f /workspace/training/run_assignment.py
test -f /workspace/training/setup_4090.sh
cd /workspace/training
```

Phải thấy **RTX 4090**, `nvcc` **release 12.8**, còn đủ dung lượng, và hai lệnh `test` không báo lỗi. Nếu thiếu, kiểm tra ảnh CUDA 12.8 development hoặc việc chép thư mục trước khi cài mã. Giữ nguyên thư mục `/workspace/training` trong suốt run; chép đè bằng phiên bản mã khác có thể làm kiểm tra identity từ chối resume.

## 6. Trên Vast: kiểm tra và giải nén dữ liệu

Trong `/workspace/training`, chạy:

```bash
sha256sum /workspace/archive.zip
DATA_SHA='DAN_SHA256_DA_GHI_LAI_TU_WINDOWS_VAO_DAY'
python3 prepare_data.py --archive /workspace/archive.zip --destination /workspace/data/treefinder --sha256 "$DATA_SHA"
test -f /workspace/data/treefinder/tile_info224_v3.csv
test -f /workspace/data/treefinder/tile_info224_v3_aux.csv
find /workspace/data/treefinder/tiles224_v3/tiles224_v3 -maxdepth 1 -name '*.tif' | wc -l
```

Thay giá trị `DATA_SHA` bằng chuỗi `$DataSha` từ Windows. SHA256 phải **trùng tuyệt đối**; `prepare_data.py` từ chối giải nén nếu không trùng, rồi kiểm tra CRC và đường dẫn trước khi giải nén. Nếu tải thiếu hoặc hỏng, quay lại SFTP và dùng `reput`. Lệnh `find` phải in **15489**. Thư mục `tiles224_v3/tiles224_v3` lặp hai lần là cấu trúc thật của archive; chương trình đã hỗ trợ.

## 7. Cài môi trường và chuyển tệp W&B chung

```bash
cd /workspace/training
bash setup_4090.sh
```

Lệnh cài đặt tạo `.venv` Python 3.11, cài PyTorch CUDA 12.8 và biên dịch MMCV. Bước `check` phải vượt qua thử forward/backward của toán tử CUDA. Nếu đã cài xong và muốn kiểm tra lại mà không cài lại, dùng `bash setup_4090.sh check`.

Nhóm dùng **một khóa W&B chung** trong tệp `.env` đã điền sẵn. Chủ dự án gửi tệp này riêng cho từng bạn qua kênh riêng tư; **không đưa `.env` vào GitHub, notebook, ảnh chụp hoặc log**. Tệp `.env.example` trên GitHub chỉ là mẫu, không có khóa. Nếu chủ dự án chỉ có `.env` trên instance Forest hiện tại, từ **PowerShell của chủ dự án** có thể tải về như sau, với địa chỉ và cổng Connect của instance đó:

```powershell
$TeamEnv = "$env:USERPROFILE\Downloads\snag-team.env"
scp -i $VastKey -P $VastPort "root@${VastHost}:/workspace/vast_single_gpu/.env" $TeamEnv
```

Sau khi nhận tệp qua kênh riêng tư, mỗi bạn lưu nó trên Windows và, **từ PowerShell của chính bạn**, tải lên instance của mình **sau khi mục 5 đã tạo thư mục `/workspace/training`**:

```powershell
$TeamEnv = "$env:USERPROFILE\Downloads\snag-team.env"
Test-Path -LiteralPath $TeamEnv
scp -i $VastKey -P $VastPort $TeamEnv "root@${VastHost}:/workspace/training/.env"
```

`Test-Path` phải in `True`. Quay lại **terminal Vast** và kiểm tra tệp mà không hiện khóa:

```bash
cd /workspace/training
chmod 600 .env
grep -q '^WANDB_API_KEY=.' .env && echo 'Đã có khóa W&B'
grep -E '^(WANDB_ENTITY|WANDB_PROJECT|WANDB_RUN_PREFIX)=' .env
```

Phải thấy `WANDB_ENTITY=gdkiet2006-fpt-university` và `WANDB_PROJECT=treefinder-main`. Nếu W&B xác thực thất bại, chủ dự án kiểm tra tệp `.env` riêng tư rồi gửi bản đúng; chạy lại cùng lệnh nhiệm vụ. Không dán khóa W&B vào chat để hỏi lỗi.

## 8. Trên Vast: chạy nhiệm vụ được giao

Ở terminal Vast, luôn bắt đầu từ thư mục mã:

```bash
cd /workspace/training
```

**Random — một lệnh chạy đủ ba seed theo thứ tự:**

```bash
.venv/bin/python -u run_assignment.py --task random --data /workspace/data/treefinder --output /workspace/results/snag_fixed_proposal_eb8
```

**East → West:**

```bash
.venv/bin/python -u run_assignment.py --task e_to_w --data /workspace/data/treefinder --output /workspace/results/snag_fixed_proposal_eb8
```

**West → East:**

```bash
.venv/bin/python -u run_assignment.py --task w_to_e --data /workspace/data/treefinder --output /workspace/results/snag_fixed_proposal_eb8
```

**Colorado → các bang khác:**

```bash
.venv/bin/python -u run_assignment.py --task colorado --data /workspace/data/treefinder --output /workspace/results/snag_fixed_proposal_eb8
```

Mỗi bạn chỉ chạy lệnh ứng với nhiệm vụ được giao. `run_assignment.py` tự bỏ qua seed có `result.json` hợp lệ; seed chưa xong sẽ resume từ recovery checkpoint tương thích. Nếu bị gián đoạn trước checkpoint đầu tiên, nó bắt đầu lại từ update 0 sau khi xác nhận identity. Random chỉ được coi là xong khi **cả ba seed** đã có `result.json`; tệp `three_seed_summary.json` ghi mean và độ lệch chuẩn.

Để phiên chạy không chết khi SSH mất kết nối, có thể chạy lệnh nhiệm vụ trong `tmux`:

```bash
tmux new -s snag_training
```

Sau khi vào `tmux`, chạy **một** lệnh nhiệm vụ ở trên. Bấm `Ctrl+B`, rồi `D` để rời màn hình mà vẫn giữ tiến trình. Khi kết nối lại Vast:

```bash
tmux attach -t snag_training
```

Nếu ảnh hệ thống chưa có `tmux`, cài bằng `apt-get update` rồi `apt-get install -y tmux` trước khi chạy. Không mở hai phiên huấn luyện cùng GPU trên một instance.

## 9. Theo dõi, resume và xử lý lỗi

Từ terminal Vast, xem lịch thực tế của nhiệm vụ và seed 42 (với Random, thay seed nếu cần):

```bash
cat /workspace/results/snag_fixed_proposal_eb8/THAY_TASK/seed_42/schedule_audit.json
```

Thay `THAY_TASK` bằng `random`, `e_to_w`, `w_to_e` hoặc `colorado`. Recovery checkpoint được ghi mỗi **100 update**; validation diễn ra mỗi `min(2000, steps_per_epoch)` update. Warmup kết thúc sau **1500 update**; prototype có thể bắt đầu ở **update 2001** nếu có đủ miền nguồn. `checkpointing` trong dòng log là **gradient checkpointing để giảm VRAM**, khác với recovery checkpoint trên đĩa. Không tự tắt hoặc đổi microbatch giữa một run.

Riêng Colorado, validation dự kiến mỗi **122 update**. Nếu F1 không cải thiện sau lần kiểm định đầu, quy tắc patience 5 có thể dừng ở **update 732**, trước khi kết thúc warmup hoặc bắt đầu prototype. Đây là lịch đã được chủ dự án xác nhận giữ nguyên, không phải lỗi cần tự sửa trên instance.

Khi SSH đứt, kết nối lại, vào `tmux` nếu có, và xem chương trình còn chạy hay không. Nếu tiến trình đã dừng, chạy lại **đúng lệnh nhiệm vụ cũ**, cùng `--data`, `--output`, thư mục mã đã tải và `.env`. Không xóa `latest.pt`, `best.pt`, `.sha256`, `identity.json` hay cache. Nếu báo identity mismatch, dừng và giữ nguyên thư mục kết quả để kiểm tra; không ép resume bằng mã, dữ liệu hoặc lịch khác.

Nếu báo hết VRAM, giữ `execution_audit.json`, dòng lỗi và dòng `SELECTED EB8 EXECUTION`; không tự sửa batch. Nếu báo lỗi CUDA/MMCV, chạy lại `bash setup_4090.sh check` và ghi kết quả. Nếu W&B lỗi, kiểm tra `.env` riêng tư nhưng **không gửi khóa**. Nếu dữ liệu lỗi, so SHA256 và chạy lại `prepare_data.py`. Nếu đĩa đầy, dùng `df -h /workspace`; không xóa checkpoint hoặc kết quả trước khi sao lưu.

Sau khi hoàn thành, xem tóm tắt:

```bash
cat /workspace/results/snag_fixed_proposal_eb8/three_seed_summary.json
```

Tài liệu này chỉ hướng dẫn chạy. Kết quả khoa học phải dựa trên `result.json`, W&B, checkpoint tốt nhất và báo cáo validation của từng nhiệm vụ; không suy ra chất lượng từ training loss đơn lẻ.
