# 发布 Nuvex Mac

在已登录 GitHub CLI 的仓库目录中运行。工作流只接受手动触发，使用所选 main 提交构建，不读取本机未提交的文件。提交前请检查公开内容和 Git 作者信息。

```sh
# 试运行，仅保留七天的 Actions 构建产物
gh workflow run mac-release.yml --ref main -f version=1.2 -f build=3
gh run list --workflow mac-release.yml --limit 3

# 确认版本、构建号和 main 提交无误后，显式发布
gh workflow run mac-release.yml --ref main -f version=1.2 -f build=3 -f publish=true
```

试运行会从 GitHub 下载打包产物，检查 SHA-256 和 ZIP 完整性。运行结果中 `package` 和 `verify-dry-run` 应通过，`publish` 应跳过。

首次打包使用 macOS 26 Intel 构建机。若 GitHub 提示无法分配构建机，可在 Actions 中重跑失败任务，打包任务将改用 macOS 26 Apple 芯片构建机。两种环境都生成同时支持 arm64 和 x86_64 的通用包。用 CLI 重跑时，先核对任务名称和发布模式。重跑会沿用原来的提交和发布选项。

```sh
gh run view "$RUN_ID"
gh run rerun "$RUN_ID" --failed
```

版本号为两段或三段数字，不带 v。构建号为正整数。示例的 1.2 对应标签 v1.2，已存在的标签不会被覆盖。若上传中断，请先检查 Releases 列表中是否有未完成的草稿。

工作流从工程复制临时 Info.plist 设置版本，打包 Apple 芯片和 Intel 通用应用。用本地临时签名，未经 Apple 公证。构建阶段检查签名、架构、版本、必要资源和本机路径。独立的发布任务只在选择发布时获得仓库内容写权限，上传 ZIP 和 SHA256SUMS.txt 后重新下载校验。

若要在 Mac 上复现打包，执行以下命令。产物位于 `.build/mac-release/` 下。此命令不会创建 GitHub Release。

```sh
GITHUB_REPOSITORY_OWNER="$(gh repo view --json owner --jq .owner.login)" bash Scripts/package-mac.sh 1.2 3
```

iOS 使用[本机 TestFlight 流程](TestFlight.md)，与 GitHub 发布任务分开。
