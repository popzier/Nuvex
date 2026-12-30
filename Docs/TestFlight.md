# 在 Mac 本机发布 TestFlight

自动化只负责归档、签名校验和上传。测试组分配、Beta 审核及正式上架均由开发者在 App Store Connect 手动确认。已有测试组的自动分发设置仍然生效。

## 首次配置

在受信任的 Mac 上用 Xcode 登录开发者账号。用自己团队已签名的 Nuvex 归档和 App Store Connect 中的数字 Apple ID 绑定目标。脚本从归档读取 Team ID 和 Bundle ID，保存在用户目录下的 `~/Library/Application Support/Nuvex/TestFlight/`，不会把它们写入工程。

```sh
python3 Scripts/testflight.py init "$ARCHIVE" --apple-id "$APP_ID"
python3 Scripts/testflight.py check "$ARCHIVE"
```

## 发布

在已检查的源码根目录执行。示例版本号和构建号需要按实际情况调整。

```sh
# 试运行会签名并校验临时归档，随后清理，不上传
python3 Scripts/testflight.py release --version 1.2 --build 4

# 正式执行会保留 .build/testflight/ 下的归档并上传到 TestFlight
python3 Scripts/testflight.py release --version 1.2 --build 4 --publish
```

脚本核对签名、应用标识、团队、版本和构建号。不会改动工程版本或自动覆盖已有归档。上传中断后先在 [App Store Connect](https://appstoreconnect.apple.com/) 检查处理状态。仅在确认没有上传时用 `python3 Scripts/testflight.py upload "$ARCHIVE"` 重试已有归档。

本机必须开机、联网，且 Xcode 能访问签名身份。遇到登录过期或钥匙串锁定时需在本机处理。不要在未审查的源码上使用发布凭据。脚本拒绝在 GitHub Actions 中运行。日志可能含个人路径或签名信息，请勿公开。

## 可选的本机 API 密钥

默认使用 Xcode 已登录的账号。需要命令行查询 Apple 处理进度时，可按 [Apple 团队密钥说明](https://developer.apple.com/help/app-store-connect/get-started/app-store-connect-api/) 创建团队密钥。团队密钥适用于该团队的所有 App。下载仅有一次机会，妥善保存原始文件，勿放入仓库或聊天。

```sh
python3 Scripts/testflight.py configure --issuer "$ISSUER_ID" --key "$KEY_PATH"
python3 Scripts/testflight.py status "$ARCHIVE" --wait
```

导入后优先使用本机密钥。配置目录权限为 700，文件为 600。导入保留原始下载文件，请妥善保管。密钥遗失时应在 Apple 后台撤销。
