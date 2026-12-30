# 贡献指南

感谢参与 Nuvex。开发环境、代码职责和测试入口见 [开发指南](Docs/Development.md)。

## 提交修改

1. 从当前主分支创建功能分支，保持单次修改的目标明确。
2. Swift 页面负责展示与交互，核心数据和协议逻辑优先放入 `Core/Apple/`；推理实现放到 `Backends/`，通过 `Core/Inference` 接口接入；共享界面组件复用现有主题与组件。
3. 修改 Agent 源码后用锁文件重建 `Core/AgentRuntime/Generated/PiAgent.js`。修改原生 SDK 时同步维护文档和相关测试。
4. 运行 `bash Scripts/check-unit.sh`、相关构建及 `python3 Scripts/check-public-release.py`。
5. 在 Pull Request 中说明问题、最终行为、验证结果，以及需要设备或模型才能复现的条件。

不要提交模型文件、个人开发团队默认值、设备标识、账户凭证或本机绝对路径。不要将本地测试生成的文件与已有测量证据混在一起；新实验应说明环境、模型、参数和结果。

## 更新推荐模型

1. 核对原模型许可和每个 GGUF 发布者在指定提交中的模型卡、许可与 NOTICE。确认对目标用途的授权，记录转换、量化或分片组合方式。不要根据模型系列推断授权。
2. 在 [Weights.json](Core/Resources/Weights.json) 中填写原模型链接、SPDX 许可标识、修改说明及每个分片的发布者、许可、固定下载地址和 SHA-256。复核后同步 [许可检查脚本](Scripts/check-model-licenses.py) 的审核清单。目前仅收录已核对的 Apache-2.0 来源，新增其他许可时还需补充相应正文、展示和测试。
3. 用 `python3 Scripts/check-model-licenses.py --print-notices` 预览并核对内容，更新 [模型声明](MODEL_LICENSES.md) 中 `<!-- reviewed-models -->` 后的段落。运行 `python3 Scripts/check-model-licenses.py`。CI 离线比对已审核记录，不下载权重，也不代替人工审阅上游条款。

## 报告问题

请提供系统与 Xcode 版本、设备型号、推理来源、复现步骤、预期与实际行为。附日志前删除 API Key、令牌、配对信息、个人路径和私人对话。性能问题还需提供模型名称、量化方式和采样参数。

敏感漏洞不要直接附在公开 Issue 中，处理方式见 [SECURITY.md](SECURITY.md)。

## 代码许可

提交贡献前请确认你有权提供相应代码，并接受项目的 [MIT License](LICENSE)。第三方代码需保留来源与原有许可声明。

新增平台和推理 backend 前请阅读 [架构边界](Docs/Architecture.md) 与 [backend 贡献说明](Backends/README.md)。
