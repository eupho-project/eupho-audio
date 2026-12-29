# Eupho Audio · 声音处理器

`eupho.audio` 通过 Tenon 原生 Git 快照或源码目录交付。安装一个包，分别启用和授权两个处理器。两者独立从 Core 领取原件，不互相调用或共享用户数据。

| 模块 | 输出 | 推理生命周期 |
|---|---|---|
| `eupho.audio.ambient` | [环境音事件](modules/ambient/description.json) | PANNs，CPU，每份录音启动一个子进程 |
| `eupho.audio.asr` | [带起止时间的语音记录](modules/asr/description.json) | OpenMOSS 0.9B，ARM64 昇腾 NPU，单个常驻子进程 |

## 安装和启动

1. 从受信的 [Git 提交或干净源码目录安装](docs/testing.md#从-git-或本地目录安装)。安装只复制清单选中的程序和随包工具，不下载模型，也不替用户授权。
2. [启动器](launch)用随包 uv 分别准备 Python 3.14.8 控制进程和各自所需资源。只启用环境音不会安装 ASR 模型或 NPU 依赖，反之亦然。需要 Linux glibc 2.28+、系统 CA、Git、Bash 4.1+、`/proc`、GNU 基础工具、tar/gzip 和 flock，不要求预装 Python、PyTorch 或 FFmpeg。ASR 另外需要昇腾环境。
3. 建议启动前从已安装的包根执行[预热](docs/testing.md#模块预热)：`./launch ambient --prewarm` 或 `./launch asr --prewarm`。只能在运行账号的 `TENON_MODULE_CACHE` 下准备；模型站点不可达时可用 `--sources` 导入已核验的本地资源。初次准备可能联网，缓存完整后可离线启动。准备失败不报告 Ready，任务期间不下载。

受限解码器在包内，只读执行。缓存与程序分开，不能用 Tenon 包指纹替代缓存资源校验。手动清理或迁移缓存后需重新准备。更新程序不要求重新获取摘要未变的权重。

## 开发入口

在非 root Linux 环境中使用 Python 3.14.8 和可执行的 `/var/tmp`，无需模型即可跑[离线测试](docs/testing.md#离线测试)：

```sh
python3.14 -BS -m unittest -v
```

| 位置 | 内容 |
|---|---|
| [包清单](package.toml) · [公共任务协议](modules/common/main.py) | `eupho.processor` 2.0 的 `describe`、`start` 与 `eupho.task_context` 回调（环境音 4.0，ASR 4.1） |
| [推理进程](modules/ambient/worker.py) · [PANNs](modules/ambient/panns.py) · [前向计算](modules/ambient/cnn14.py) | 每次任务独立加载权重，见[真实模型验收](docs/testing.md#真实-panns-推理) |
| [环境音处理](modules/ambient/processor.py) · [能力描述](modules/ambient/description.json) | 个人设置、逐窗事件检测、候选记录 |
| [原件流](modules/common/source.py) · [解码](modules/common/decoder.py) | Tenon Pipe 单次接收、长度与摘要核验、AAC-LC / PCM16 WAV 转单声道 PCM |
| [合成向量](tests/ambient.vectors.json) · [业务测试](tests/test_ambient.py) | 对照事件类别、时间、峰值和失败边界 |
| [模型准备](modules/ambient/prepare.py) · [解码器重建](vendor/decoder/share/source/build_decoder.py) | 模型按摘要缓存；解码器随包交付，不在启动时编译 |

## 录音时间怎么处理

受限 FFprobe 读取单音轨信息，FFmpeg 解码为 16 kHz 单声道 PCM16。支持 16–48 kHz 单/双声道 AAC-LC（M4A/MP4）和 PCM16 WAV。输入最多 128 MiB，有效录音为 1 秒至 31 分钟。

环境音和语音转写共用 **±128 ms（含边界）** 的时长容差，以兼容部分历史录音。去除已核实的 AAC 编码填充后，音轨时长与原件声明时长在容差内时取较短者：多出的尾部在分窗前裁掉，缺少的部分不补零。超过容差、时间轴中断或解码不完整均拒绝。容差是模块内部常量，不是用户设置。

## 静态管理员配置

两个模块各自从 Tenon 初始化消息读取部署配置。文件在运行根下，全部字段可省略。修改后重启对应模块生效，不需要重新安装模型。未知字段、非法值或不支持的设备会阻止就绪，不会自动切换设备。个人设置不能覆盖这些字段。

`config/eupho.audio.asr.toml`（以下为默认值）：

```toml
device = "npu"  # 仅支持昇腾 NPU
batch_size = 16
```

`batch_size` 为 1–16 的整数，限制同一份录音每批的窗口数，不是并发录音数。**升级后不配置也会默认按 16 窗组批**。若设备余量不足或需要原来的串行行为，可设为 `1`。批大小和组内顺序可能影响断句、标点、正文和时间戳，详见[对照实验](docs/asr-batching.md)。

### 环境音 CPU 线程数

`config/eupho.audio.ambient.toml`（示例）：

```toml
device = "cpu"  # PANNs 仅支持 CPU
cpu_threads = 8
```

`cpu_threads` 默认取 `min(16, 可用逻辑 CPU 数)`，只接受 `1` 到初始化时 CPU 亲和性允许的逻辑 CPU 数之间的整数。该值只设置 PANNs 子进程的 `OMP_NUM_THREADS`，不是进程总线程数或 CPU 硬配额。若另设了容器 CPU 时间配额，请按配额显式调低。

## 语音转写

`asr` 只在 Linux aarch64 上运行，管理员准备驱动、`/usr/local/Ascend/cann`、一个可见且有足够余量的昇腾设备。配套验证环境为 910B3 和 CANN 9.0.0。没有 CPU 回退。推理使用[独立 Python 3.12 环境](modules/asr/npu/pyproject.toml)，不混用控制进程的解释器或环境音的 CPU 依赖。

[模块启动](modules/asr/main.py)后，[常驻进程](modules/asr/worker.py)以 BF16 加载[固定的 OpenMOSS 模型](modules/asr/moss.py)，加载成功才就绪。每次处理一份原件，按原始顺序分批传送 PCM，不传任务句柄、账号或原件路径。跨任务只复用模型，不拼接前文；换绑或取消在途推理时丢弃子进程，后续任务重新准备。无外部推理端口。

[断句和时间映射](modules/asr/processor.py)按原语言转写，保留口语、重复及短答，不做润色或翻译。模型以带时间戳的语段返回文字；解析时丢弃所有说话人标签，不提取声纹、不匹配身份。每条 `speech` 记录使用 `eupho_audio.speech.v1`，数据为 `text`、预留的空对象 `speaker`、`model_version`。无个人设置。处理器只接受 `handle`、`input`，包括空对象在内的 `settings` 均不接受。

模型推理窗口最多 30 秒，尽量从低能量处切开，不漏读或重复采样。优先逐句记录；同一时间段内的多句话按实际停顿尝试细分，证据不足时保留原段，不按字数猜测时间。长句可能在窗边界断开，不跨原件合并。每个非静音窗口只推理一次，不缩窗重算。纯零 PCM 和正常无文字窗口算成功，产生零条记录。生成超限、时间戳非法、格式损坏或疑似循环时只丢弃相应窗口，继续后续窗口，保留原始时间。生成时每 64 个新 token 检查一次循环，达到原有重复阈值时可提前结束该窗并报告失败，不提交前缀。未提前结束的窗口仍做完整校验。重复检测是启发式判断，不修改文字，不能保证区分所有真实重复和模型退化。

同一批内各窗单独计算生成预算、结束标记和循环判定。纯零窗不送入模型，末批不足时不补其他录音。若推理进程退出或整批超时，本批已送入模型的所有窗口分别标记失败，不重试；后续批次可重新启动子进程。

**ASR 按窗口报告覆盖情况。** 全部正常时仍用 `complete({handle, size, sha256})`；全部失败时用 `fail`，不提交记录。正常和失败窗口并存时，只提交正常窗口的记录，在 `complete` 中附上 `coverage`，即使正常窗口全是静音、没有记录，也属于部分成功。缺口按原件起点计时，只报告区间和固定原因码，不写入 `speech` 记录。详见[部分成功验收](docs/testing.md#单窗口失败与部分成功)。

输入校验、任务绑定、整体超时、结果限额和传输或回执错误仍按任务级规则处理，不能把未核验的前缀当作部分成功发布。

## 一条环境音事件如何产生

每份录音只加载一次 `Cnn14_DecisionLevelMax`，任务结束释放权重引用。按 16 kHz 采样位置每 30 秒切一窗，窗内重采样至 32 kHz，使用 CPU FP32 推理。不足 320 ms 的尾窗只在模型内部补足计算长度，不延长事件。

AudioSet 527 类各自按 10 ms 网格过滤。模型将较粗的预测做最近邻插值，网格间隔不代表能独立分辨每个 10 ms。连续达标且达到最短时长才保留，记录区段峰值。不同类别可以重叠；相邻窗口独立判断，不跨窗合并，边界两侧都过短时不产生事件。

新记录的 `data.label` 使用[简体中文类别名](modules/ambient/labels.zh-CN.json)，例如“说话声”“雨声”“脚步声”。527 类均按 AudioSet `class_id` 离线映射，不调用翻译服务。历史记录不改写；检索或聚合同一类别时请使用 `class_id`，不要依赖显示名称。

默认阈值 `0.5`，最短 `200 ms`。`all` 保留所有达标类别，`exclude_speech` 只排除“说话声”（`/m/09x0r`），不去掉同时发生的其他事件。结果使用 `eupho_audio.ambient.v1`，证据为 `inferred`。无命中返回空列表；缺窗、模型故障或超限时不返回部分候选。

## 包与身份

按 [Eupho Package 模板](https://github.com/eupho-project/eupho-package-template/tree/db409b1af1ca0f43c61317741db582f3a5c0a7dc)组织。`eupho.audio` 0.5.0 中两个模块均提供 `eupho.processor` 2.0。环境音 0.4.0 仍要求 `eupho.task_context` 4.0，身份、设置和记录格式不变。**ASR 0.2.0 必须绑定 4.1**，即使是全窗成功也不降级到 4.0。升级前先确认 Core 提供对应版本，并核准服务许可。两个模块需独立启用，用户另行授权录音输入，不补扫历史。

使用[支持 Pipe 的 Tenon](https://github.com/eupho-project/tenon-host/blob/96370915c357f82a95ceff36e7044dec2296bc99/docs/protocol/pipe.md)。两端都须声明 `pipe = true`，无需独立 Pipe 许可。

模块只接受 `eupho.core.main` 的调用。环境音使用领取时的设置快照。确认接手后，在任务反向绑定上创建 `receive` 管道，调用一次 `open({handle, pipe_id})`。仅在收到与任务声明相符的 `{size}` 后分块读取，校验长度与 EOF，计算 SHA-256。回执不明时关闭本地端点并尽力撤回，不重开、不降级。

候选逐条等待回执，最后通过 `complete` 提交长度和摘要，由 Core 核验后整批发布。撤权不打断已领取任务；宿主停机或绑定丢失则取消本次工作。输入不适用走 `reject`，运行故障走 `fail`，未知终态不重发。

[来源与再分发](NOTICE) · [Apache-2.0](LICENSE)
