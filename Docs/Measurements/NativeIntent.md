# 创作总是趋向计数器的复核

后续已增加运行验收与本地自动修复，[最终五类、六个需求用例已全部通过](LocalIntentFollowing.md)。本页保留前一轮诊断及当时的未通过结果。

当前代码曾在每次原生创作提示中完整注入 `NativeScript.sample`，其内容是计数器。SDK 文档、页面风格和计数器代码在前，实际请求在后，小模型容易照抄示例的结构与交互。此前主要验证“生成计数器、再修改计数器”，没有覆盖不同业务需求，属于测试覆盖不足。

同时，原生编辑器会传入当前 main.js。在已打开的计数器里继续输入，属于编辑这个项目，当前计数器源码也会成为上下文。首页“创作”才会创建新的独立项目。普通请求路径会传递用户原文，没有把原文硬改成计数器的逻辑。

以上是代码能够确认的来源与风险，不能据此断言每一次不符合预期的结果都只有同一个原因。

## 改动

- 普通创作移除完整计数器示例，用户需求置于提示前部，并明确需求优先于参考材料。
- 保留不带具体业务功能的 JavaScriptCore 语法参考，说明 State、render 和组件用法，避免模型误用 React、JSX、imports 或 exports。
- 保留“添加计数器示例”的主动入口，未改动已有小程序源码或运行数据。
- 新增本地意图测试入口与 `Scripts/check-native-intents.py`，检查实际输入、输出和保存恢复，不只检查文件是否生成或页面能否打开。

仅移除示例而不补语法参考时，本地 3B 曾输出 React 代码或只有图标注释，不能作为最终可用方案。因此最终保留中性的运行时语法参考，但不再示范计数器业务。

## 本地行为验证

Qwen2.5-Coder-3B-Instruct Q4_K_M，模拟器 CPU、4 线程、温度 0。测试强制使用本地 Engine，禁止远程回退，每例是新项目。

| 请求 | 结果 | 实际证据 |
| --- | --- | --- |
| 留言板，输入后保存，重开仍显示 | **通过** | 输入“你好Nuvex”、触发保存、新建运行会话后仍显示留言 |
| 摄氏转华氏，输入后实时更新，支持小数 | **失败** | 生成了换算界面，但代码只在按“转换”按钮时更新，未满足实时要求；0→32 检查即失败 |

[留言板源码及行为](native-intent-validation/fixed/note.json)、[温度换算源码及失败](native-intent-validation/fixed/converter.json)、[本地原始模型输出](native-intent-validation/fixed/)、[修改前对照](native-intent-validation/before/converter.json)。没有手工修改生成代码以使测试通过。模型每例最多沿用现有校验流程修复一次。

修改前的温度测试也生成了换算内容，而不是完整计数器，但遗漏变量或没有按要求实时更新。这进一步说明：固定模板确有偏置风险，**3B 模型本身的需求跟随与运行时语法能力也不稳定**。去掉模板不能被表述为已经可靠实现任意请求。

本轮不再把计数器演示通过当作通用小程序生成能力通过。两个新业务中一项通过、一项失败，尚未达到全部需求验收通过。

## 复测

```bash
xcodebuild -quiet -project Apps/iOS/Nuvex.xcodeproj -scheme Nuvex -configuration Debug \
  -derivedDataPath .build/DD -destination 'generic/platform=iOS Simulator' build
python3 -B Scripts/check-native-intents.py --label fixed --cases converter note
```

当前温度用例未通过，脚本会保存两例结果并返回失败状态。模拟器最后回到应用库，未继续停留在计数器编辑页。Debug/Release 构建与 103 项 Python 测试通过；这些构建与回归通过不代表模型的两项业务测试全部通过。
