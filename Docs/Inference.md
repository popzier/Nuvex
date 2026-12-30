# 端侧推理与历史基准测试

以下命令均从仓库根目录运行。历史性能记录保留其原有测试条件，不代表所有设备的表现。


## 在 Mac 上打开

用 Xcode 打开 [Nuvex.xcodeproj](../Apps/iOS/Nuvex.xcodeproj)，选择 Nuvex 和一个 ARM64 iPhone 模拟器。要求 iOS 17 或更高版本。已包含两个平台的静态库，常规编译无需重新拉取 llama.cpp。项目不把大模型打进 App 包。真机库针对 iPhone 16 Pro 构建，使用 I8MM、FP16 和 DotProd 指令。在其他芯片上部署前，请确认支持这些指令或调整 [构建脚本](../Scripts/build-llama.sh) 中的架构参数后重编。

启动后，从「设置 → 本地模型」下载、切换模型、导入文件和重新扫描。也可在 Mac 上把已经下载的权重直接拷贝到模拟器。先在 Simulator 里启动一个 iPhone，然后在工程目录执行以下命令。

```bash
Scripts/simulator.sh qwen4
```

指定 `SIMULATOR_ID` 可选择某个已启动的模拟器。命令的第二个参数可传入一条测试问题。只有 Debug 构建识别测试参数。脚本仅操作模拟器。

仓库内的模拟器库在支持 I8MM 的 M2 Pro 上构建。换到其他 Apple Silicon Mac 前，使用 `sysctl -n hw.optional.arm.FEAT_I8MM` 检查支持情况。若返回 0 或未找到该键，运行 `SIM_I8MM=0 Scripts/build-llama.sh iphonesimulator` 重编。构建脚本在未指定该变量时按本机能力选择指令集。

### 只在模拟器测速

上述步骤完成后，以下命令直接复用已安装的 Debug 应用和权重，不连接真机。模拟器默认使用 CPU 权重重排，最多 8 线程。部分 iOS 模拟器的 Metal 实现无法正确执行该模型，本工程的模拟器版本仅提供 CPU 路径。速度来自 Mac 硬件，详见[模拟器对照记录](../Docs/Measurements/Simulator.md)。

```bash
Scripts/benchmark-simulator.sh qwen4 cpu 4 64
Scripts/benchmark-simulator.sh qwen4 repack 8 64
Scripts/benchmark-simulator.sh qwen4 repack 8 256
python3 Scripts/metrics.py --sampling Docs/Measurements/sim-state-app-new-[234].json
python3 -B Tests/VerifyState.py
```

每条测速命令会重新启动模拟器里的「Nuvex」。脚本检查模型、模式、线程、回答和记录 ID，再把最新 JSON 写入 `.build/`。同一配置重复执行时会更新对应文件，多次测量可逐轮另存用于比较。最后两条 Python 命令用已有数据核对题目、回答、采样 ID 和耗时。接入 MTP 前，M2 Pro 上[普通解码](../Docs/Measurements/State.md)的三轮输入中位数为 75.06 token/s，连续输出中位数为 34.14 token/s。

模拟器版复用上下文的计算线程池，并在 llama.cpp 的 BF16、IQ1_S、IQ1_M、IQ2_XXS、IQ2_XS、单行 Q4_K、Q5_K 和 Q8_0 运算中使用 [ARM NEON 实现](../Scripts/Native)。单词元解码时，符合条件的 gate 和 up 投影共享一次输入量化并与 SwiGLU 融合。1 至 8 个词元的小批次中，八个专家的加权结果按原顺序在一个计算节点相加。新版还并行计算 IQ2_XXS 的四个输出行，并优化了专家选择和残差运算。详见[专家计算、路由与模拟器 App 实测](../Docs/Measurements/Rows.md)。单会话的循环层直接写回状态，省去中间副本。投机验证使用独立的临时状态以支持回滚。详见[循环状态、批量验证和 App 实测](../Docs/Measurements/State.md)。真机上尚未验证这些改动。可用 `Scripts/check-native.sh` 运行数值测试，需要本地已解压的 b13721 源码。对照组的构建方式见[复测说明](../Docs/Measurements/Simulator.md)。

常规测速使用温度 0。要测聊天默认温度 0.7，可以执行下列命令。模拟器 Debug 测试固定随机种子为 7319，单独保存采样耗时和 token ID。日常聊天仍随机采样，不记录这些调试信息。加 `SIMCTL_CHILD_QWEN_ORIGINAL_SAMPLER=1` 可切回原版 llama.cpp 采样器作为对照。

```bash
Scripts/check-simulator.sh
SIMCTL_CHILD_QWEN_BENCH_CHAT=1 Scripts/benchmark-simulator.sh qwen4 repack 8 64
python3 Scripts/metrics.py --sampling .build/sim-qwen4-repack-8-max64-chat.json
python3 Tests/CompareAnswers.py --tokens Docs/Measurements/sim-chat-old-1.json .build/sim-qwen4-repack-8-max64-chat.json
```

### 在模拟器 App 中使用 MTP

选择内置 Qwen4，打开「推理设置」，选择「CPU + 权重重排」，把温度调到 0，再打开「多词元预测（MTP）」。回复详情可查看命中数与预测数。预测层已包含在原有 GGUF 内，首次切换时会重载模型。普通聊天默认关闭此选项，非零温度和内存降档时暂停预测。模拟器设为 8 线程可使用专门的双行计算内核。支持 I8MM 的默认构建会直接映射预测层三块专家权重，省去 432 MiB 重排副本，详见[预测层内存对照](../Docs/Measurements/MappedMTP.md)。

在启用 I8MM 的 8 线程模拟器上，MTP 默认使用[动态草稿词表和双行验证](../Docs/Measurements/DraftHead.md)。草稿层只计算 100,864 个候选分数，主模型仍计算全部 248,320 项。额外语言测试中草稿的命中率有所下降。需要对照完整草稿词表时，可在模拟器启动命令前设置 `SIMCTL_CHILD_QWEN_MTP_FULL_VOCAB=1`。

另有[模拟器多候选实验版](../Docs/Measurements/Depth.md)，按近期命中率和当前预测分数每次提出 1 至 3 个候选。它沿用内置预测层和同一份量化权重。使用 `Scripts/check-depth.sh` 的输出目录运行 `Scripts/build-depth-app.sh`，再在实验版中打开 MTP 并选择 8 线程。常规构建保留单步 MTP，真机路径不变。

[模拟器计算与缓存对照](../Docs/Measurements/Compute.md)记录了多候选 App 的编程和写作实测、单独的 Metal 输出投影测试和两档专家缓存回放。运行 `Scripts/profile-verification.sh --routes "$build"` 可从多候选构建采集真实专家选择，计算不同缓存策略的逻辑请求量。采集时的耗时不用于测速。

[专家计算与预测长度实测](../Docs/Measurements/ExpertTiles.md)对比了同一专家处理三、四条输入时的权重解包和线程调度。模拟器库默认启用，设置 `QWEN_SIM_MULTI_EXPERT=0` 可构建旧版对照。五候选和七候选仅限独立测试程序，实验版 App 仍最多使用三个候选。

[多候选验证的投影和循环状态优化](../Docs/Measurements/Core.md)记录了 Q5_K、BF16 和循环层的逐位核对与整模对照。仅 `Scripts/check-depth.sh` 生成的模拟器实验构建使用这些改动。设置 `QWEN_DEPTH_CORE=0` 可重建上一版。用 `Scripts/benchmark-gaps.sh "$build"` 可以单独比较两种候选停止规则。

[八线程同步和小批量投影](../Docs/Measurements/Team.md)实验用 `QWEN_DEPTH_TEAM=all Scripts/check-depth.sh` 创建。将该目录交给 `Scripts/build-depth-app.sh` 可构建模拟器 App。使用 CPU 权重重排、8 线程、MTP 和温度 0 可复现解码路径。独立程序还会合并小算子，App 保留逐节点取消检查。

[专家解包与停止响应实验](../Docs/Measurements/Fold.md)在八线程版本上增加 IQ1_S 和 IQ2 的多输入内核，并允许采用原子停止标记的模拟器 App 合并部分小算子。256 MiB 三值缓存仅用于独立对照。构建及逐词元复测命令见报告。

[多候选验证的共享输入实验](../Docs/Measurements/Stream.md)回放 413 个量化投影，再用完整模型和 App 交替对照。两至四行共享打包未带来稳定加速，模拟器已恢复上一版。[固定七候选实验](../Docs/Measurements/Eight.md)另测一次验证八行的耗时，只在独立测试程序启用。

[索引共享和专家合并实验](../Docs/Measurements/Selection.md)在模拟器 App 中完成两轮交替测试，编程和写作归纳分别为 55.16、44.05 token/s。编程两轮的提速方向不同。用 `Scripts/check-selection.sh "$team" "$fold"` 构建并核对跨预算、回滚、清空会话后的词表分数，再按报告构建模拟器 App。常规 Xcode 构建和 iPhone 版本不包含这些实验改动。

[多候选专家矩阵实验](../Docs/Measurements/Matrix.md)用 ARM I8MM 复用同一专家的解码权重。独立引擎编程达到 68.56 token/s，完整 App 两项合并速度均有下降，因此保留为模拟器对照实验。使用 `Scripts/check-matrix.sh "$sel"` 构建并运行长上下文和真实路由回放。

[对话刷新与页面调入](../Docs/Measurements/Preview.md)回到索引共享版，比较逐次更新和合并更新。模拟器保留合并版，编程、写作归纳分别为 53.33、45.81 token/s。两轮合计中间更新减少 62.1%，编程速度低于同轮对照。用 `QWEN_PREVIEW_AB=1 Scripts/check-fold-app.sh "$team" "$fold" "$sel"` 构建同一推理引擎的两种界面版本。模拟器 Debug 测试记录增加首词到完成阶段的进程缺页、页面调入和中间文本更新次数。

[多候选专家预取](../Docs/Measurements/Paging.md)在同一份模拟器 App 内交替关闭和开启预取。分别预热两类题目后，关闭时编程、写作归纳分别为 60.32、45.19 token/s，按实际路由提前提示 down 权重为 57.65、45.28 token/s。模拟器保留合并刷新，默认关闭预取。用 `Scripts/check-paging.sh "$sel"` 构建实验程序，用 `Scripts/profile-paging.sh "$paging"` 单独测量动态验证各类算子的耗时。

[动态草稿和线性注意力投影](../Docs/Measurements/Linear.md)按第一候选与第二候选的分差选择草稿长度。完整模拟器 App 编程 56.21、写作归纳 46.22 token/s。单次加载的独立对照中，编程从 65.67 到 65.95 token/s，写作归纳原版受到页面调入影响。模拟器保留新版供继续测试。用 `Scripts/check-linear.sh "$paging"` 构建，按报告复测实际调度和输出 ID。

[多路门控和历史状态复制](../Docs/Measurements/Gate.md)在当前模拟器穷举核对向量指数，完整 App 编程为 60.09、写作归纳为 44.28 token/s，同轮原版分别为 62.04、42.73。由于编程回退，模拟器恢复上一版。用 `Scripts/check-gate.sh "$linear"` 构建独立实验。

[模拟器专家缓存的解码与回收实测](../Docs/Measurements/Expand.md)在独立的 llama.cpp 程序里测试按需展开、暂停、清空和恢复。使用 `Scripts/check-expand.sh "$build"` 构建并验证，再将其输出目录交给 `Scripts/benchmark-expand.sh`。这套临时缓存与 iPhone 设置中的 Metal 专家缓存分开，App 没有默认启用它。

新版[主模型验证测试](../Docs/Measurements/Verification.md)记录了共享专家解包、路由双行计算和线程同步的实测。运行 `Scripts/profile-verification.sh` 可单独统计各类节点耗时，采样只在独立测试进程中开启。下列命令分别检查输出层的每个分数、交错运行四轮草稿对照、核对已保存的测试记录。

```bash
Scripts/check-draft-head.sh
Scripts/benchmark-draft-head.sh
python3 -B Tests/VerifyDraftHead.py Docs/Measurements/draft-app
python3 -B Tests/VerifyRowKernels.py --app-dynamic Docs/Measurements/verify-app
python3 -B Tests/VerifyRowKernels.py --target Docs/Measurements/verify-release
```

下列命令分别测试真实引擎的多轮会话、已安装 App 的单轮编程任务、两套问题的交错对照。最后三条分别核对[上一版专家计算优化](../Docs/Measurements/Rows.md)、[预测层直接映射版](../Docs/Measurements/MappedMTP.md)和[初版 MTP](../Docs/Measurements/AppMTP.md)的记录。

```bash
Scripts/check-app-mtp.sh
SIMCTL_CHILD_QWEN_BENCH_SUITE=code SIMCTL_CHILD_QWEN_BENCH_MTP=1 Scripts/benchmark-simulator.sh qwen4 repack 8 256
Scripts/benchmark-app-mtp.sh
python3 -B Tests/VerifyAppMTP.py Docs/Measurements/rows-app
python3 -B Tests/VerifyAppMTP.py Docs/Measurements/mapped-app
python3 -B Tests/VerifyAppMTP.py
```

### 独立进程实验

使用 `Scripts/benchmark-mtp.sh 256` 可以在模拟器上单独测试 Qwen4 自带的多 token 预测，并逐一比对贪心输出 ID。该命令校验 Mac 上已有权重，直接运行独立程序。实验不会改动已安装的 App。在支持 I8MM 的 Mac 上，运行 `QWEN_MTP_EXTENDED=1 QWEN_MTP_PARALLEL=1 Scripts/benchmark-mtp.sh 64` 可比较单步、两步、三步预测、置信度筛选、片段查找和并行量化。详见[实验记录](../Docs/Measurements/MTP.md)。

参考 MobiInfer 的[跨层专家预取与投机解码实验](../Docs/Measurements/Lookahead.md)在独立模拟器进程中运行。`Scripts/benchmark-lookahead.sh 256` 对比普通解码、提前提示系统调页和主动读页。DFlash2 需单独在 Mac 上准备约 240 MB 的草稿模型，运行 `Scripts/benchmark-dflash.sh --download` 后用 `Scripts/benchmark-dflash.sh 64 3` 对照。两项实验均不改变 App 的权重或默认解码方式。给 MTP 或 DFlash2 脚本设置 `QWEN_BENCH_SUITE=code` 可另测 Swift 与 Python 编程题。

## 选择权重

| 模型 | 格式 | 总大小 | 用途 |
| --- | --- | ---: | --- |
| Qwen4-35B-A3B | IQ1_S 主权重 + Q1_0 PLE 表 | 12.63 GB | 目标模型，低比特会损失精度 |
| Qwen2.5-0.5B-Instruct | Q4_K_M | 491 MB | 可选小模型，快速检查导入和对话 |

Qwen4 的 A3B 表示每个词元只激活部分参数，仍然需要完整权重和查找表。项目使用 [Unsloth 的 UD-IQ1_S 第一分片](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ1_S)，搭配 [qmint 的 1-bit PLE 第二分片](https://huggingface.co/qmint-ai/Qwen4-35B-A3B-GGUF/tree/7acd7297d85b72626b40b06462dd290f5ade15d2/QM-IQ3_S-1bitPLE)。这是一套社区量化组合。两片一共 912 个张量，保留了 PLE。另一个选项来自 [Qwen 官方小模型仓库](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF)。实际文件、上游版本和 SHA-256 固定在 [Weights.json](../Core/Resources/Weights.json)。 App 和命令行下载器优先使用魔搭固定版本地址，模型大小与 SHA-256 保持不变。当前只有 Qwen4 的 qmint 1-bit PLE 第二分片未找到一致的魔搭镜像，仍保留原始 Hugging Face 地址；已有模型无需重新下载。

- **直接下载到设备**。建议用 Wi-Fi，保持 App 在前台。切到后台会暂停下载，重新打开后可续传。下载弹窗会估算剩余空间。完成 SHA-256 校验后，App 直接重命名临时文件，无需为第二份权重预留空间。
- **在 Mac 下载后导入**。运行下方命令，生成的文件保存在 `Models/`。已有完整文件时只校验，不重复下载。两个分片已匹配同一组文件名，请勿只导入一片。
- **导入自己的模型**。在「文件」中同时选中一个模型的全部 GGUF 分片。分片需保持标准的 `-00001-of-00002.gguf` 等连续命名。对于其他量化版本，首片必须是 `qwen4exp` 或 `qwen2` 架构的聊天模型。仅导入可信文件。App 检查文件结构，第三方导入文件的来源和哈希由提供方确认。
- **自己量化**。从已有浮点权重制作 GGUF 的方法见 [量化指南](../Docs/Quantization.md)。这里的通用量化预设与内置的两片组合不同。

```bash
python3 Scripts/download.py qwen4
# 可选的快速测试权重
python3 Scripts/download.py qwen25
```

## iPhone 16 Pro

在 Xcode 里选自己的 Signing Team、可用 Bundle ID 和已解锁的设备，使用 Run。已配置 [Extended Virtual Addressing](https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.kernel.extended-virtual-addressing) 供大文件映射，签名描述文件需支持该能力。也可在设置好签名后使用 `Scripts/install.sh`，运行 `Scripts/install.sh --help` 查看参数。脚本会请求开发签名并安装 Release 到真机。下文的自动测速需要 Debug 构建。

已下载的 GGUF 可经 Finder 的「文件」拖入「Nuvex」根目录，再在 App 中点「重新扫描」。这种方式可避免从其他目录导入时产生额外副本。请勿在推理期间移动、修改或替换映射中的文件。

**真机上需要关注内存、存储和发热。** 12.63 GB 是文件总大小。扩展寻址只增加虚拟地址范围。App 按需访问映射页，默认关闭权重重排，关闭 MTP，显式开启 PLE 懒加载。初次回答和长问题可能很慢。如果存储频繁换页、设备过热或系统终止了进程，可以先把上下文调到 512、回复上限设为 64、线程调到 2。仍然不稳定时可手动换小模型。模拟器依赖 Mac 内存和存储，不能预测真机性能。

内置 Qwen4 在真机的「推理设置」提供以下选择。本轮真机已设为 CPU + 权重重排、4 线程、温度 0，MTP 默认关闭。Metal 和专家缓存仍可手动选择。模拟器使用 CPU。

[真机投机解码与优化](../Docs/Measurements/PhoneMTP.md)已接入 iPhone 的常规构建。选择 CPU + 权重重排、4 线程和温度 0，可开启 MTP 并选择最多预测 1、2、3 个词元。主模型始终验证全部候选。使用 `Scripts/build-phone-mtp.sh "$linear"` 重建，使用 `Scripts/benchmark-phone-mtp.sh` 复测。

| 推理方式 | Qwen4 的处理方式 |
| --- | --- |
| CPU | CPU 和 Accelerate，关闭主片整文件预读 |
| CPU + 权重重排 | 针对内置 IQ1_S 主片重排部分稠密矩阵，实测常规 CPU 模式之外约多占 1.3 GiB 进程内存，适用于较长输出 |
| Metal | 将稠密层交给 GPU，路由专家权重保留在 CPU 端 |
| Metal + 专家缓存 | 缓存活跃专家，加快输入处理。可选 768 MiB 或 2 GiB，较大缓存会占用更多运行内存 |

iPhone 本地对话默认上下文上限为 256K（262,144 词元），默认单次回复上限为 128 词元。Mac 本地推理使用相同的上下文上限。实际窗口受模型训练长度限制，按输入和回复预算分段分配缓存，长输入会先估算缓存内存需求。采用 [Qwen4 关闭思考的文本模板](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/tokenizer-compat/chat_template.jinja) 与[官方建议参数](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices)。消息正文与控制标记分别分词。上下文不够时先舍弃较早的完整轮次。缓存容量不变且输入前缀完全相同时复用上轮状态。本地推理接收文字，可先在 iPhone 上提取图片文字。

历史记录位于应用私有的 Application Support，启用文件保护并排除备份。可在历史列表左滑删除。权重保存在 Documents，可在模型列表点垃圾桶图标移除。移除模型不影响聊天记录。暂停的下载可以单独清理。切到后台或收到内存告警时停止生成并卸载模型。正常聊天中如模型占用期间收到内存告警，下次提问临时降低专家缓存或切到 CPU。普通 CPU 模式会缩小批次。输入框下方可恢复原设置，切换模型或更改模式、缓存也会重置临时限制。

## 真机测量

[实测报告与原始记录](../Docs/Measurements/README.md)包含 iPhone 16 Pro 六种配置的对照，以及 Mac 的本地测试数据。

点回答下方的输入输出统计，可查看问题正文、模板和历史、复用的 token 数、首 token 延迟、输入速度与连续输出速度。首 token 延迟包含模型加载。输入速度只统计本轮新处理的 token。连续输出速度按首个到末个 token 之间的间隔计算，单个 token 的回答不显示该速度。

装好 Debug 版和对应权重后，解锁 iPhone 并连接 Mac。脚本会重新启动本 App，先保存当前对话，避免打断生成。用实际设备名或设备标识替换下方的名称。若自行修改过应用标识，请设置环境变量 `BUNDLE_ID`。

```bash
Scripts/benchmark.sh "iPhone 16 pro" qwen4 cpu 4
Scripts/benchmark.sh "iPhone 16 pro" qwen4 repack 4
Scripts/benchmark.sh "iPhone 16 pro" qwen4 metal 4
Scripts/benchmark.sh "iPhone 16 pro" qwen4 cache 4
DEVICECTL_CHILD_QWEN_CACHE_MIB=2048 Scripts/benchmark.sh "iPhone 16 pro" qwen4 cache 4
DEVICECTL_CHILD_LLAMA_MOE_CACHE_DIRECT_IO=0 Scripts/benchmark.sh "iPhone 16 pro" qwen4 cache 4
```

每次分别测试一道算术题、一段中文写作和一段较长的材料归纳。上下文 1024，温度 0，默认最多生成 64 个 token。可用第五个参数更改上限。每次重新启动进程，三题之间保留已加载模型，使用独立对话。测试前台运行，不会写入用户聊天历史。记录保存在 Mac 的 `.build/` 下，包含测试问题、回答、计时和进程级内存峰值。常驻内存包含映射文件的驻留页，进程内存占用和常驻内存分别报告。更多对照资料见[推理引擎比较](../Docs/Backends.md)和[权重访问量估算](../Docs/Bandwidth.md)。

## 构建和检查

- [Scripts/check.sh](../Scripts/check.sh) 运行 GGUF 和下载模块测试，编译 iOS Release 无签名包以及模拟器 Debug 包。加 `--network` 可使用小文件测试真实 HTTPS 续传。存在小模型时会额外调用 Mac 推理测试。
- [Scripts/smoke.sh](../Scripts/smoke.sh) 通过同版本 macOS 框架验证 Swift 推理路径。首次使用需下载约 82 MB 的官方框架。传入单个文件或首片路径。设置 `QWEN_EXTENDED=1` 可额外验证多轮、取消、重新构建上下文和输入限制。
- [Scripts/build-llama.sh](../Scripts/build-llama.sh) 从固定版本 [llama.cpp b13721](https://github.com/ggml-org/llama.cpp/releases/tag/b13721) 构建 arm64 iPhone 和模拟器静态库。需要 Xcode、CMake 和网络或已缓存的源码包。脚本关闭 CPU 模式的整片权重预读，并在模拟器构建时应用上述点积优化。许可见 [Vendor/llama-LICENSE.txt](../Vendor/llama-LICENSE.txt)。

```bash
Scripts/check.sh --network
QWEN_BENCH=1 QWEN_MODE=metal Scripts/smoke.sh Models/Qwen4-35B-A3B-IQ1_S-PLE1-00001-of-00002.gguf
QWEN_EXTENDED=1 Scripts/smoke.sh Models/Qwen4-35B-A3B-IQ1_S-PLE1-00001-of-00002.gguf
```

## HTML 编程 Agent（pi）

首页「询问」和「聊天与历史」只提供普通聊天。「创作」生成原生应用。旧 HTML 项目从桌面进入编辑。描述页面需求后，嵌入的 pi Agent 核心调用本地文件工具生成 HTML；继续对话可修改同一项目。点「项目与预览」查看页面、切换源码或刷新。内联 CSS 和 JavaScript 可运行，预览不加载外部网络资源。

每个对话保存在 `Application Support/Conversations/<UUID>/`，包含对话、pi 消息状态和独立的 `files/` 文件夹。删除对话保留作品。模型请求现通过 Mac 转发。

模拟器验证使用 `Scripts/check-coding.sh`（需已启动模拟器且 App 内已有 Qwen4 权重）。该脚本验证真实模型创建页面、第二轮编辑、历史恢复及 WKWebView 按钮交互。运行时依赖、重建方法和首版限制见 [AgentRuntime](../Core/AgentRuntime/README.md)。
