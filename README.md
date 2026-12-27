# Eupho Audio · 声音处理器

`eupho.audio.ambient` 是一个 Tenon 处理器。Eupho Core 交付一份已授权的录音，模块在本地完成受限解码和 PANNs CPU 推理，返回零到多条环境音事件。以 Tenon 原生 Git 快照或目录交付，无需先装配成品。目标为 Linux ARM64；也提供 Linux x86_64 工具用于开发验证。

## 安装和启动

1. 从受信的 [Git 提交或干净源码目录安装](docs/testing.md#从-git-或本地目录安装)。安装只复制清单选中的程序和随包工具，不下载模型，也不替用户授权。
2. 首次启用 `eupho.audio.ambient` 时，[启动器](launch)用随包 uv 准备 Python 3.14.8、Tenon SDK 和 `ambient` 依赖，再按[资源清单](modules/ambient/assets.json)获取 PANNs 权重与 527 类表。其他模块不会因此下载。需要 Linux glibc 2.28+、系统 CA、Git、Bash 4.1+、`/proc`、GNU 基础工具、tar/gzip 和 flock，不要求预装 Python、PyTorch 或 FFmpeg。
3. 建议启动前从已安装的包根执行[预热](docs/testing.md#模块预热)：`./launch ambient --prewarm`。只能在运行账号的 `TENON_MODULE_CACHE` 下准备；模型站点不可达时可用 `--sources` 导入已核验的本地资源。初次准备可能联网，缓存完整后可离线启动。准备失败不报告 Ready，任务期间不下载。

受限解码器在包内，只读执行。缓存与程序分开，不能用 Tenon 包指纹替代缓存资源校验。手动清理或迁移缓存后需重新准备。更新程序不要求重新获取摘要未变的权重。

## 开发入口

在非 root Linux 环境中使用 Python 3.14.8 和可执行的 `/var/tmp`，无需模型即可跑[离线测试](docs/testing.md#离线测试)：

```sh
python3.14 -BS -m unittest -v
```

| 位置 | 内容 |
|---|---|
| [包清单](package.toml) · [模块入口](modules/ambient/main.py) | `eupho.processor` 2.0 的 `describe`、`start` 与 `eupho.task_context` 4.0 回调 |
| [推理进程](modules/ambient/worker.py) · [PANNs](modules/ambient/panns.py) · [前向计算](modules/ambient/cnn14.py) | 每次任务独立加载权重，见[真实模型验收](docs/testing.md#真实-panns-推理) |
| [环境音处理](modules/ambient/processor.py) · [能力描述](modules/ambient/description.json) | 个人设置、逐窗事件检测、候选记录 |
| [原件流](modules/ambient/source.py) · [解码](modules/ambient/decoder.py) | Tenon Pipe 单次接收、长度与摘要核验、AAC-LC / PCM16 WAV 转单声道 PCM |
| [合成向量](tests/ambient.vectors.json) · [业务测试](tests/test_ambient.py) | 对照事件类别、时间、峰值和失败边界 |
| [模型准备](modules/ambient/prepare.py) · [解码器重建](vendor/decoder/share/source/build_decoder.py) | 模型按摘要缓存；解码器随包交付，不在启动时编译 |

## 录音时间怎么处理

受限 FFprobe 读取单音轨信息，FFmpeg 解码为 16 kHz 单声道 PCM16。支持 16–48 kHz 单/双声道 AAC-LC（M4A/MP4）和 PCM16 WAV。输入最多 128 MiB，有效录音为 1 秒至 31 分钟。

去除已核实的 AAC 编码填充后，录音时长与原件声明时长相差 **不超过 100 ms** 时取较短者：多出的尾部在分窗前裁掉，缺少的部分不补零。超过容差、时间轴中断或解码不完整均拒绝。容差是模块内部常量，不是用户设置。

## 一条事件如何产生

每份录音只加载一次 `Cnn14_DecisionLevelMax`，任务结束释放权重引用。按 16 kHz 采样位置每 30 秒切一窗，窗内重采样至 32 kHz，使用 CPU FP32 推理。不足 320 ms 的尾窗只在模型内部补足计算长度，不延长事件。

AudioSet 527 类各自按 10 ms 网格过滤。模型将较粗的预测做最近邻插值，网格间隔不代表能独立分辨每个 10 ms。连续达标且达到最短时长才保留，记录区段峰值。不同类别可以重叠；相邻窗口独立判断，不跨窗合并，边界两侧都过短时不产生事件。

默认阈值 `0.5`，最短 `200 ms`。`all` 保留所有达标类别，`exclude_speech` 只排除 AudioSet 的 `Speech`（`/m/09x0r`），不去掉同时发生的其他事件。结果使用 `eupho_audio.ambient.v1`，证据为 `inferred`。无命中返回空列表；缺窗、模型故障或超限时不返回部分候选。

## 包与身份

按 [Eupho Package 模板](https://github.com/eupho-project/eupho-package-template/tree/206fdcf67de8098f6f4e7e5ea2e4279726a41fc0)组织。`eupho.audio` 0.3.0 保留模块身份、设置、记录格式和 `eupho.processor` 2.0，原件传输只支持 `eupho.task_context` 4.0 和 Tenon Pipe。后续纯 ASR 使用独立身份 `eupho.audio.asr`，单独授权、单独读原件，不做说话人识别或编号，不提供通用推理服务。

使用[支持 Pipe 的 Tenon](https://github.com/eupho-project/tenon-host/blob/96370915c357f82a95ceff36e7044dec2296bc99/docs/protocol/pipe.md) 和 Eupho Core 0.15.0。两端都须声明 `pipe = true`，无需独立 Pipe 许可。安装本包后，管理员批准服务许可，用户授权录音输入范围。

模块只接受 `eupho.core.main` 的调用。确认接手后按本次设置快照处理，在任务反向绑定上创建 `receive` 管道，调用一次 `open({handle, pipe_id})`。仅在收到与任务声明相符的 `{size}` 后分块读取，校验长度与 EOF，计算 SHA-256。回执不明时关闭本地端点并尽力撤回，不重开、不降级。

候选逐条等待回执，最后通过 `complete` 提交长度和摘要，由 Core 核验后整批发布。撤权不打断已领取任务；宿主停机或绑定丢失则取消本次工作。输入不适用走 `reject`，运行故障走 `fail`，未知终态不重发。

[来源与再分发](NOTICE) · [Apache-2.0](LICENSE)
