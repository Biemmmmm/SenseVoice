# SenseVoice 本机适配 TODO

## 目标

将 SenseVoice 适配为本机可长期运行的 CPU ASR 服务，优先满足个人语音输入、短音频低延迟识别和长音频 VAD 分段识别。

目标机器基线：

- NixOS 25.11，x86_64
- AMD Ryzen 7 4800H，8 核 16 线程，AVX2
- 62 GiB 内存
- AMD Renoir/Vega 集显，无 NVIDIA/CUDA；不以非官方 ROCm 为默认路径
- 规范项目入口为 `devenv shell` / `devenv shell -- <command>`

上游基线：`FunAudioLLM/SenseVoice@35a9b45369f72f79083f1d98ee78175f0ea53eed`。

## 实验纪律

- [x] 开始改动前记录版本、依赖锁、配置快照、验证命令和最近一次已知可用输出
- [x] 一次只改变一个主变量；分开测试运行时、量化方式、服务实现和依赖策略
- [x] 新路径显式启用，通过提升检查前不替换默认可用路径
- [x] 用测试、日志、RTF、延迟和内存数据归因，不用主观推断代替证据
- [ ] 实验破坏可用性时先恢复最近一次已知可用路径

## P0：项目治理与可复现环境

- [x] 新增项目级 `AGENTS.md`，写明 NixOS/devenv 入口、实验纪律和公网前端资产规则
- [x] 新增最小 `devenv.nix`，使用 Python 3.12，提供 C/C++、CMake、FFmpeg、libsndfile 和 `uv`
- [x] 新增依赖锁；固定官方 CPU-only `torch==2.12.1`，并以受测兼容层替代已无匹配版本的 TorchAudio
- [x] 补齐 `uvicorn`、`python-multipart` 等服务运行依赖
- [x] 新增 `dev-guard.toml`，声明环境、静态检查和测试命令
- [x] 验证 `devenv shell -- true`、`dev-guard quick` 和 `dev-guard deep`
- [x] 禁止向系统 Python 全局安装依赖

## P1：建立可用的 CPU FastAPI 基线

- [x] 以 `SENSEVOICE_DEVICE=cpu` 建立短音频推理基线
- [x] 使用应用 lifespan 加载模型，提供 `/health` 和 `/ready`
- [x] 使用 `torch.inference_mode()`，避免推理时构建 autograd 图
- [x] 避免在异步事件循环中直接执行阻塞推理
- [x] 增加有界并发、背压和明确的过载响应
- [x] 限制上传文件大小、音频时长、批量数量和允许的音频类型
- [x] 校验 `keys` 数量与上传文件数量一致
- [x] 缓存按采样率创建的 resampler
- [x] 增加结构化错误、超时、请求日志和推理耗时字段
- [x] 为长音频接入 VAD；短音频继续保留低延迟直推路径
- [x] 默认监听 `127.0.0.1:50000`，不得无意暴露到公网或局域网

## P2：建立 GGUF CPU 基线

- [x] 通过 `devenv shell --` 构建 `runtime/llama.cpp`
- [x] 下载并校验官方 SenseVoiceSmall Q8/F16 与 FSMN-VAD GGUF
- [x] 使用同一组音频比较 PyTorch CPU、GGUF Q8 和 GGUF F16
- [x] 记录冷启动、模型加载、首包延迟、端到端延迟、RTF、峰值 RSS 和识别文本
- [x] 覆盖中文、粤语、英文、静音、噪声、短音频和长音频
- [x] 先确定本机已知可用线程数，再考虑调优；不要直接假设 8 线程最优

## P3：将 GGUF CLI 重构为长驻服务内核

- [ ] 将模型加载、VAD、FBank、推理和 CTC 解码拆为可复用 C++ API
- [ ] 模型和 VAD 权重只加载一次，不按请求或分段重复加载
- [ ] 复用 CPU backend 和可安全复用的 allocator/context
- [ ] 将线程数、VAD 分段长度和量化模型改为显式配置
- [ ] 为 Python/FastAPI 提供稳定的进程间接口或窄绑定层
- [ ] 保持现有 `/api/v1/asr` 响应契约，必要变更必须版本化
- [ ] 进程异常时返回可诊断错误，不静默回退到另一条运行时

## P4：基于 profiler 的 CPU 热路径优化

- [ ] 分别测量音频解码、重采样、FBank、VAD、encoder、CTC 和后处理
- [ ] 缓存窗函数、Mel filterbank 和可复用的位置编码数据
- [ ] 评估避免每个 VAD 分段重建计算资源
- [ ] 评估在计算图内执行 CTC argmax，减少完整 logits 回传和内存带宽
- [ ] 评估固定形状短音频计算图复用
- [ ] 比较不同线程数和 CPU affinity；同时观察桌面交互和功耗
- [ ] 只有在 CER/文本回归门禁通过后才接受 Q4 或其他更激进量化

## P5：服务化、测试与交付

- [x] 新增单元测试：输入校验、重采样、标签清理、VAD 分段和错误映射
- [x] 新增集成测试：真实音频请求、模型就绪、长音频和并发过载
- [x] 固化一组黄金音频及预期文本；记录允许的识别差异
- [x] 提供 CPU-only Dockerfile；不得基于 CUDA 镜像或声明 `gpus: all`
- [x] 持久化模型缓存，验证离线重启
- [x] 提供启动、停止、日志、健康检查、升级和回滚 runbook
- [ ] 如需局域网访问，单独配置 `0.0.0.0`、NixOS firewall 和访问控制并做真实 LAN 验证
- [ ] 任何公网 WebUI 发布前，补齐生产构建、压缩/混淆、禁止公开 source map 和 public assets 检查门禁

## 提升为本机默认 ASR 路径的验收门槛

- [x] `dev-guard deep` 通过
- [x] 静态检查、单元测试和集成测试通过
- [x] 服务冷启动、模型下载后离线重启和异常恢复均验证
- [x] 短音频单路实时识别稳定，长音频 VAD 链路稳定
- [x] 同一黄金集上识别质量不低于已知可用基线
- [x] 给出真实的 RTF、P50/P95 延迟、峰值 RSS、CPU 占用和并发上限
- [x] 默认路径不依赖 CUDA、非官方 ROCm 或系统级 Python 包
- [x] 文档中的命令与实际规范入口一致

## 暂不纳入首轮范围

- 模型重新训练、蒸馏或结构改造
- 为 Renoir/Vega 集显维护非官方 ROCm 路径
- 高并发多租户或公网匿名 ASR 服务
- 在没有基准证据前切换框架、量化方案或默认运行时
