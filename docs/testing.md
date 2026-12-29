# Eupho Audio 交付与验收

[首页](../README.md) · [CI](../.github/workflows/check.yml) · [模板](https://github.com/eupho-project/eupho-package-template/tree/db409b1af1ca0f43c61317741db582f3a5c0a7dc)

## 离线测试

在 Linux 非 root 账号、可执行的 `/var/tmp` 下，从仓库根运行。单测使用 Python 3.14.8 标准库、Bash 4.1+、`/proc`、GNU 工具和 binutils，不导入 PyTorch，不下载模型。系统 FFmpeg 仅用于生成合成 AAC 输入，不参与模块解码。

```sh
uv lock --check --offline
uvx ruff@0.17.7 check .
uvx ruff@0.17.7 format --check .
uvx pyright@1.1.414 --pythonpath "$(command -v python3.14)"
bash -n launch
python3.14 -BS -m unittest -v
python3.14 -BS -m tests.audio --decoder-bin "$PWD/vendor/decoder/$(uname -m)" --encoder "$(command -v ffmpeg)"
```

- [交付测试](../tests/test_delivery.py)核对启动器、两种架构的可执行文件、uv 归档和解码器源码摘要。[模型资源测试](../tests/test_panns.py)用小文件验证按摘要复用、更新失败保留旧版本、下载中断、损坏与本地导入。
- [原件流](../tests/test_source.py)和[解码](../tests/test_decoder.py)测试分块接收、长度、EOF、摘要、±128 ms 边界及超出 1 µs 时拒绝、历史 AAC 多出 2,048 个 16 kHz 采样时的尾部裁剪、只读输入、超时与取消回收。[合成录音回归](../tests/audio.py)还验证多音轨拒绝、20 ms 时间断点、199/200 ms 尾窗和 30 分钟全覆盖。`--quick` 跳过长录音。
- [事件检测](../tests/test_ambient.py)将[向量](../tests/ambient.vectors.json)中的 `runs` 展开为 10 ms 分数并对照 `expected_ms`。另验后窗失败和 4096 条 / 8 MiB 限额。[任务测试](../tests/test_module.py)覆盖调用方、个人设置、任务反向绑定创建 `receive` 管道、严格 `open` 回执、撤回、连续派单、换绑和未知回执。

CI 另用与 [SDK 锁](../pyproject.toml) 相同的 Tenon 修订运行[真实 Pipe 读写回归](../tests/pipe.py)。本机已有对应源码时可离线运行，验证超过管道容量的 2 MiB 合成字节、背压、EOF 和摘要；不验证宿主交付或 Core 的授权逻辑。

```sh
PYTHONPATH="${TENON_SRC:?Tenon 源码根}/sdk/python" python3.14 -BS -m tests.pipe
```

## 从 Git 或本地目录安装

配套基线：[Tenon](https://github.com/eupho-project/tenon-host/tree/96370915c357f82a95ceff36e7044dec2296bc99) 和支持 [Server #166](https://github.com/eupho-project/eupho-server/issues/166) 的 Eupho Core。环境音要求 `eupho.task_context` 4.0；ASR 要求 4.1，只有 4.0 时不得启动 ASR 或回退提交。先更新宿主和 Core，再安装声明 `pipe = true` 的音频包，核对并批准对应版本的服务许可。以下只用于新建的隔离测试根，不对正在运行的实例执行管理命令。先准备受信 `TENON` 二进制和含本改造的 Git 来源。未合入的改动不能通过远端 `dev` 验证；可以用本机仓库绝对路径和已提交的完整修订。

```sh
set -eu
: "${TENON:?宿主绝对路径}" "${URL:?受信 Git URL 或本地仓库绝对路径}" "${REF:?分支、标签或完整提交}"
WORK=$(mktemp -d /var/tmp/eupho-check.XXXXXXXX)
ROOT="$WORK/runtime"
"$TENON" --root "$ROOT" inspect --git "$URL" --ref "$REF"
```

独立审阅来源、提交、完整交付内容、服务许可和指纹。Git 模式只使用 Git 原始文件和执行位，不展开 LFS。也可以将两条命令中的 `--git "$URL" --ref "$REF"` 同时换成干净的源码目录绝对路径。目录模式会递归交付清单选中的目录内的**所有**文件，包括未跟踪文件、隐藏文件及缓存；`.gitignore` 不能保护它们。不要把模型或缓存放入源码树。

```sh
"$TENON" --root "$ROOT" install --git "$URL" --ref "$REF" --approve --expected-fingerprint "${APPROVED:?填入已核准的 sha256-v1 指纹}"
"$TENON" --root "$ROOT" status
```

安装时不执行模块。仅为实际启动或显式预热的模块准备依赖。`--ref` 固定完整提交时不会自动跟随分支。本指南只使用全新隔离实例，不涉及 Core 数据迁移或授权继承。仅将同名 `eupho.audio` 目录包换到 Git 来源时，使用显式 `upgrade --git`，不是直接 `--tracked`；变更须先停宿主、核查存储兼容性、备份、独立复核新来源及指纹，并同步实例的来源审批策略。详见 [Tenon 交付与升级](https://github.com/eupho-project/tenon-host/blob/96370915c357f82a95ceff36e7044dec2296bc99/docs/developer/delivery.md)。

## 模块预热

以模块运行账号在**已安装的只读包根**执行。下面假定新实例只安装过一次该包；若存在多份，先按实际生效版本核对，不能猜测。缓存必须是包外、运行账号拥有、权限 0700 的真实目录。预热不读 stdin，stdout 只留给 Tenon；不会注册服务或触发推理。

```sh
export TENON_MODULE_CACHE="$ROOT/cache/eupho.audio.ambient"
mkdir -p -m 700 "$TENON_MODULE_CACHE"
set -- "$ROOT"/packages/eupho.audio/*
test "$#" = 1
PKG=$1
(cd "$PKG" && ./launch ambient --prewarm)
```

[启动器](../launch)持锁准备当前架构的 uv 和受管 Python 3.14.8，按 [uv.lock](../uv.lock) 安装 SDK 和 `ambient` 依赖组。[准备逻辑](../modules/ambient/prepare.py)对照[资源清单](../modules/ambient/assets.json)，只补齐缺失或损坏的权重与类别表。每项在同文件系统临时目录校验长度与 SHA-256 后原子替换；旧摘要仍可用于回退。缓存不属于 Tenon 程序指纹，必须与业务数据分开保护。不要在运行中清空或移动缓存。

首次准备需要可用的 Git、系统 CA 和网络。网络慢时可先单独预热，正常启动最多 600 秒。无法访问模型站时，可以指定**仅含本地模型输入**的受信目录，使用未改名的 `panns.pth` 和 `class_labels_indices.csv`：

```sh
(cd "$PKG" && ./launch ambient --prewarm --sources "${MODEL_INPUTS:?模型目录绝对路径}")
```

`--sources` 只改变两项模型资源来源，缺失或损坏不回退联网；Python、Git SDK 和 wheel 的冷缓存仍需要网络。启动器先离线同步依赖，失败才按同一份锁在线获取。如果宿主只报告 `broken pipe` 或启动超时，请先在已停止的隔离根执行前述 `--prewarm`，从 stderr 区分 Git、Python、wheel 和模型下载失败。保留已验证的缓存，修复网络后重试，不要修改校验值。预热完成后，在同一机器同一目录断网重启，确认没有再次下载、模型文件未重写，且初始化帧和 `describe` 正常。

### ASR 预热与验收

控制入口使用 3.14.8；另以 uv 和 [NPU 锁](../modules/asr/npu/uv.lock) 准备 Python 3.12.13、PyTorch 2.10.0、torch-npu 2.10.0 和 Transformers 5.14.1。仅在 Linux ARM64 的独立缓存下运行。先确认管理员已经配置 CANN 9.0.0、驱动、单个可见的 910B3 及设备权限。若实际资源不足，请勿停止其他工作负载腾出空间。准备不启动推理子进程，首次启用时须有至少 8 GiB 空闲设备内存；进程设置 14% 的 PyTorch NPU 分配器上限，不是整机资源保证。

```sh
ASR_CACHE="$ROOT/cache/eupho.audio.asr"
mkdir -p -m 700 "$ASR_CACHE"
(cd "$PKG" && TENON_MODULE_CACHE="$ASR_CACHE" ./launch asr --prewarm)
```

[模型清单](../modules/asr/assets.json)锁定上游修订、16 个文件的大小和摘要，使用原始 BF16 safetensors，**包括会被 Transformers 执行的三个 Python 文件**。批准程序前须审核模型代码和来源，不信任任意同名文件。模型目录约 1.8 GB；启动时复查完整集合和摘要，在私有临时目录内离线加载。若预先有完整同版本快照，可在预热命令末尾加 `--sources /绝对路径/模型目录`，不是指定环境音资源。必须保留独立缓存，不能将两个解释器的虚拟环境直接复制到不同路径。

[ASR 回归](../tests/test_asr.py)使用替身验证时间范围、短答、空段、截断、错误响应、取消清理和常驻复用；[任务回归](../tests/test_asr_module.py)验证初始化、无设置和换绑。ARM64 CI 还检查 NPU 依赖锁及 3.12 入口导入，不接入设备或下载模型。

在隔离运行根验证[静态管理员配置](../README.md#静态管理员配置)：ASR 默认 `device = "npu"`、`batch_size = 16`，设置为 `1` 时逐窗推理；`0`、`17`、布尔值、其他设备或未知字段须在模型启动前拒绝。用超过 16 窗的同一原件核实满批、尾批、纯零窗和原始顺序，连续两份录音不合批。用[批处理回归](../tests/test_asr_batch.py)检查逐行停点和批回执，用[OpenMOSS 隔离实验](asr-batching.md)比较不同批大小的耗时、显存、文字与时间戳。

### 单窗口失败与部分成功

每窗最多调用一次模型。对 token（至少连续 4 轮、覆盖至少 96 个 token）及合并各语段后的归一化文字（至少连续 6 轮、覆盖至少 64 个字母或数字）检查周期 1–96 的精确重复。连续 12 段空时间标记或同一时间区间出现 4 次也视为疑似退化。阈值为保守的内部经验值，不是识别准确率保证，不能据此直接删改一句话中的重复内容。

[生成中检查](../modules/asr/moss.py)只看当前窗口的新 token，不含提示词。每 64 个新 token 回读一次前缀，遇 EOS 或达到预算时交给终检。只有看到下一段完整的时间和说话人标记，才把上一段计入结构重复；末段只用第一个 `[` 之前的正文检查文字重复。残缺标记、单次时间异常或缺少 EOS 不触发早停。命中循环时直接丢弃整窗，原因码为 `token_repetition`、`structure_repetition` 或 `text_repetition`，不再等到 `token_limit`。未早停的窗口仍完整检查 EOS、预算、循环、格式和时间戳。

[生成回归](../tests/test_asr_generation.py)用脚本控制输出，核对检查间隔、提前停止位置、普通口语、歧义时间标记、终检兜底、缓存清理与下一窗复用。实机对照应在隔离进程使用相同合成输入、相同模型和生成预算，分别禁用和启用早停，核对正常输出和时间范围一致。可通过测试专用 logits 处理器强制生成连续变动的空时间段，比较停止位置和耗时；此类故障注入不代表真实录音的加速比。

在 4.1 绑定上检查三种终态：全窗正常只提交 `complete({handle, size, sha256})`；全窗失败只发 `fail`，不发 `emit`；混合时按原顺序提交正常窗口的记录，在同一份 `complete` 中增加 `coverage`。例如三个窗口中第二窗失败，第三窗时间不前移，`coverage` 如下：

```json
{
  "succeeded_units": 2,
  "failed_units": 1,
  "gaps": [{"start_ms": 29940, "end_ms": 59880, "reason": "token_limit"}],
  "gaps_truncated": false
}
```

- 按窗口而非记录计数，两个整数各在 1–2147483647 之间。纯零 PCM 和正常无文字窗口算成功；混合结果可以没有任何 `emit`。
- 每个可定位的失败窗口对应一个缺口，相邻也不合并。区间为相对原件起点的整数毫秒 `[start_ms, end_ms)`，按时间排序且不重叠。末端不超过元数据时长向上取整的毫秒数；采样较短时不延长。无法定位的窗口只计入失败总数。只保留前 128 个可定位缺口，超过时 `gaps_truncated` 为 `true`，否则为 `false`。
- `reason` 只用[枚举原因码](../modules/asr/quality.py)，最长 64 字符，匹配 `^[a-z][a-z0-9]*([_-][a-z0-9]+)*$`，不带原文、账号、路径或异常详情。

内部 `MOSS/2` 协议要求每批回执数量和逐窗随机标识按顺序一致。单窗请求限时 120 秒，多窗请求限时 240 秒，不能延长外层任务期限。局部超时或推理进程退出导致整批回执不完整时，丢弃该批未核验结果，对每个已提交窗口分别记缺口；纯零窗不受影响。先清理旧进程，再为下个有声批次创建新实例，不重试。原件传输错误、工作进程回执身份不符、绑定丢失、外层取消、整体超时、额度错误和候选回执异常不能按窗口失败吞掉。终态回执未知时不重发，也不补发 `fail`。

## 环境音部署配置验收

在隔离运行根中，先以空配置启动，再按[静态管理员配置](../README.md#静态管理员配置)设置 `device = "cpu"` 和 `cpu_threads = 1`，重启环境音模块。用相同合成录音派单，确认前后 PANNs 子进程的 `OMP_NUM_THREADS` 分别为默认值和 `1`，个人设置和 ASR 不变。不要以进程总线程数判断 OpenMP 的线程设置。错误设备、`cpu_threads` 为 `0`、布尔值、超出亲和性范围的值和未知字段应使初始化失败。该选项由 Tenon 在初始化时交付，预热和下方直接调用模型的脚本不读取部署配置。

## 真实 PANNs 推理

在声音仓库源码根单独执行；使用上述已预热环境。仅显式运行，不在常规 CI 下载权重。测试脚本仅合成非私人音频。

```sh
"$TENON_MODULE_CACHE/venv/bin/python" -B -m tests.panns --encoder "$(command -v ffmpeg)"
```

[推理验收](../tests/panns.py)检查静音 WAV 零条、30.2 秒 WAV 和 AAC 的“正弦波”事件（`/m/01v_m0`）及时间边界。[中文类别表](../modules/ambient/labels.zh-CN.json)必须覆盖锁定的 AudioSet 全部 527 个 ID。推理按原始 CSV 列序取分，不按中文表顺序取分；两表 ID 集合不一致时在加载权重前失败。可另建同版本 CPU 环境，加装 `panns-inference==0.1.1`、`torchlibrosa==0.1.0`、`librosa==0.11.0` 后追加 `--reference`，按[原模型参数](https://github.com/eupho-project/eupho-server/blob/26563fb584af16a3d98e507a71804cced6a80e8c/modules/preprocessing/recording/runtime/recognize.py#L212-L258)对照全部有效分数。不要修改正式运行的模块虚拟环境。

## 官方 Core 验收

按[官方指南](https://github.com/eupho-project/eupho-server/blob/e026a84a6f802240b1df9eccd11778f7bdef5ee1/docs/developer/testing.md)准备受信 Core 源码、Tenon 和私有 PostgreSQL 的运行依赖。请以本地 Core 配套指南和实际修订为准，尤其要确认 ASR 可用的 4.1 绑定。`eupho_check` 接受本地目录，不是 Git 来源管理器。指定与待验提交相同的干净源码树，使用它自己的检查指纹。动态检查会新建临时运行根，不复用上面的预热环境，目标模块可能重新下载依赖与模型。`--timeout` 是任务等待时间，不延长冷启动期限。

```sh
SRC=$PWD
python3.14 -BS -c 'from tests.audio import tone; import sys; sys.stdout.buffer.write(tone(32000))' > "$WORK/tone.wav"
uv run --directory "${EUPHO_SRC:?Core 根目录}" --locked python -m tools.eupho_check package "$SRC" --tenon "$TENON"
# 审阅后独立填入本地目录的指纹，再运行动态检查。
uv run --directory "$EUPHO_SRC" --locked python -m tools.eupho_check processor "$SRC" \
    --module eupho.audio.ambient --tenon "$TENON" --approve "${DIR_FP:?已核准指纹}" \
    --input "$WORK/tone.wav" --type audio --media-type audio/wav --duration-ms 2000 --timeout 120
```

确认有一条结果。验收后核实临时进程和实例已退出，再清理测试目录。合成事件不证明真实识别质量、吞吐指标、ARM64 实机或线上升级通过。


ASR 另在有昇腾设备的隔离测试主机上运行。沿用上面的 `WORK`、`SRC`、`TENON` 和审批指纹；仅用具备 `flite` 的测试机 FFmpeg 合成输入。以下脚本不读取任何既有录音。

```sh
ffmpeg -nostdin -v error -f lavfi -i 'flite=text=What time should we meet tomorrow:voice=rms' -ar 16000 -ac 1 "$WORK/question.wav"
ms=$(python3.14 -BS -c 'import sys,wave; w=wave.open(sys.argv[1]);print(round(w.getnframes()*1000/w.getframerate()))' "$WORK/question.wav")
uv run --directory "$EUPHO_SRC" --locked python -m tools.eupho_check processor "$SRC" \
    --module eupho.audio.asr --tenon "$TENON" --approve "${DIR_FP:?已核准指纹}" \
    --input "$WORK/question.wav" --type audio --media-type audio/wav --duration-ms "$ms" --timeout 180
```

`eupho_check` 不核对识别文本。进一步在独立预热实例逐项核验：两个测试账号分别只授权一个处理器；未授权、撤权及重传不新增任务；语音和静音连续发送，检查句首尾、空 `speaker`、模型版本、无跨任务内容；重启后核对历史；关闭时确认 worker 退出。模型和持久记录不得进入仓库或 CI 日志。
