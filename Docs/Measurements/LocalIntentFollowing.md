# 本地模型需求跟随与运行验收

本轮继续使用 **Qwen2.5-Coder-3B-Instruct Q4_K_M**。最终构建的完整回归为 **6/6 用例通过，覆盖 5 类小程序**。其中首轮生成通过 3/6，另外三项由同一本地模型根据运行反馈自动修复后通过。没有手工替换生成代码，没有切换云端模型，也没有重新训练权重。

## 最终构建的实际结果

| 需求 | 独立交互验收 | 生成次数 | 最终结果 |
| --- | --- | ---: | --- |
| 实时温度换算 | 输入 0→32、100→212、12.5→54.5、-40→-40；不点击按钮 | 2 | 通过 |
| 换一种表述的温度工具 | 同样四组数值，检验“随填写即时变化”的要求 | 2 | 通过 |
| 留言板 | 保存 A 后修改草稿 B，不覆盖 A；重开仍为 A；再次保存后重开为 B | 1 | 通过 |
| 账单分摊 | 120÷3=40.00、150÷3=50.00、100.5÷3=33.50；人数 0 显示有效人数提示 | 2 | 通过 |
| 字符统计 | `A B` 为总数 3/非空格 2，` A ` 为 3/1，中文为 4/4，空文本为 0/0 | 1 | 通过 |
| 偏好设置 | 默认夜间关闭、通知开启；切至深色/通知关闭，重开状态保留 | 1 | 通过 |

[机器可读结果与校验来源](local-intent-following/evaluation.json)、[完整执行日志](local-intent-following/run.log)。每例保存原始模型输出、拒绝原因、最终源码、Pi 工具记录和交互结果。最终写入的 main.js 与 accepted 校验记录中的源码完全一致。

## 改动

1. 用户需求置于创作提示前部，SDK 只提供中性语法参考，不注入固定计数器业务。
2. 对明确的实时输入需求，说明输入 State 和派生结果的关系；对明确的手动保存需求，说明草稿与已保存内容的区别。自动保存不会被误当成必须增加保存按钮。
3. AI 写入 main.js 前，除初始渲染外，还在独立 JavaScriptCore 实例中触发输入、保存等事件。实时表单必须出现可见输出变化；草稿修改不得覆盖已保存内容。探测结果不会写入用户存储。
4. 校验失败时把**失败的候选源码和具体错误**一起交回本地模型，避免从头盲目重写。最多三次生成，即初稿加两次修复；未通过校验不提交文件。
5. 对 `toFixed` 类型错误补充通用反馈：TextField 的值是字符串，先转换数值，再对完整计算结果格式化。没有硬编码温度换算或账单算法作为替代实现。

温度初稿仍采用按钮更新，运行检查实际拒绝了它。模型第二次在 onChange 中加入计算，随后四组数值都能随输入更新。可选的“转换”按钮仍可能存在，但测试不点击它即可完成全部换算。

账单初稿错误地对字符串调用 toFixed，原错误反馈下曾重复相同错误。加入类型说明后，本地模型生成了正确的数值转换与格式化。上述结果来自修复流程的改进，不代表裸模型首轮已经稳定。

## 验收可信度与范围

- 最终六项在同一份最终 Debug 构建上完整重跑，脚本退出状态为成功；不是只拼接中途通过的结果。
- 参数为 CPU、4 线程、温度 0、4096 上下文、1536 回复上限。来源和文件检查限定为本地 3B GGUF，禁止远程回退。
- 因主模拟器的应用曾被其他启动替换，最终回归使用独立的 iPhone 15 Pro / iOS 17.2 模拟器，宿主 Apple M2 Pro。测试驱动现在会检测应用提前退出，不再一直等待旧报告。
- 每例是新项目，输入、按钮、Toggle、保存和新运行会话均使用当前生产运行时。没有通过正则替换或手工修改模型代码来满足断言。
- 开关验收同时检查实际布尔值、文本变化及重开状态；“开启/关闭”配合带“通知”标签的开关属于有效显示，不强迫完全相同的句子。
- Debug/Release 构建、103 项 Python 测试及 NativeAuthoringTests 运行回归均通过。运行回归还验证：探测不修改已有数据、合法的显式提交功能不会被强制改为实时、自动保存不会被强制添加保存按钮。

这里证明的是上述需求和输入向量，不是任意复杂需求都能正确生成。轻量的生成校验会检查部分交互模式，具体业务算法仍需要独立验收。测试没有覆盖真机、实际键盘逐键操作、完整手势导航、iOS 26 材质外观或手机 50 token/s 目标。

## 截图

[温度换算](local-intent-following/converter.png)、[人数为零时的分摊提示](local-intent-following/split.png)、[偏好设置](local-intent-following/settings.png)、[生成的应用库](local-intent-following/library.png)。

## 复测

```bash
Scripts/check-native-authoring.sh
xcodebuild -quiet -project Apps/iOS/Nuvex.xcodeproj -scheme Nuvex -configuration Debug \
  -derivedDataPath .build/intent-following/app -destination 'generic/platform=iOS Simulator' build

# 本轮使用的独立模拟器标识保存在此文件。关闭状态时先启动，再等启动完成。
test_device_id="$(cat .build/intent-following/device-id)"
xcrun simctl boot "$test_device_id"
xcrun simctl bootstatus "$test_device_id" -b
python3 -B Scripts/check-native-intents.py --device "$test_device_id" \
  --app .build/intent-following/app/Build/Products/Debug-iphonesimulator/Nuvex.app \
  --label verified
```

记录位于 `.build/intent-validation/verified/`，本次最终证据已复制到本报告目录。主模拟器已有应用和真机数据未被覆盖。
