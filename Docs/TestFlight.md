# 从远程会话发布 iOS TestFlight

在受信任的 Mac 上使用已安装的 Xcode 和 App Store Connect 团队密钥。Mac 需要开机、可联网，并且运行命令的 macOS 用户需要能读取密钥和使用签名身份。API 密钥用于 Apple 服务身份验证。首次签名、新证书或受限的钥匙串仍可能要求本机操作。

## 一次性配置

1. 在 [App Store Connect 的用户和访问](https://appstoreconnect.apple.com/access/integrations/api) 中打开「集成」和「App Store Connect API」。首次启用可能需要账户持有人申请访问。
2. 在「团队密钥」里创建专用密钥，建议命名为 Nuvex TestFlight，上传构建可从 Developer 角色开始。团队密钥会覆盖团队中的所有 App。若需要云签名，在 Apple 开发者后台核对相应的签名权限。
3. 下载 Apple 生成的原始密钥文件并记下 Issuer ID。私钥只能下载一次，保存在个人受保护的目录，不要复制进仓库、聊天或日志。脚本会从文件名读取 Key ID。
4. 首次绑定使用自己团队签名的 Nuvex 归档和 App Store Connect 中的数字 Apple ID。已完成绑定时仅执行 configure。以下变量分别代表已有的归档路径、应用数字 ID、Issuer ID 和下载的密钥路径。

```sh
python3 Scripts/testflight.py init "$ARCHIVE" --apple-id "$APP_ID"
python3 Scripts/testflight.py configure --issuer "$ISSUER_ID" --key "$KEY_PATH"
python3 Scripts/testflight.py check "$ARCHIVE"
```

脚本把目标和密钥保存在当前用户的 `~/Library/Application Support/Nuvex/TestFlight/`。目录权限为 700，配置和密钥文件的权限为 600。导入会保留原始下载文件，请妥善备份并清理多余副本。请勿让不受信任的仓库代码或拉取请求使用此账号的密钥。密钥遗失时请在 Apple 后台撤销并更换。

`check` 只核对本机归档和配置。请用已上传过的归档执行 `status` 验证 Apple 端授权。

## 上传和查询

用 `archive` 从当前工程构建 Release，版本号沿用 Xcode 的 Marketing Version，构建号由命令传入。若已有待发布的签名归档，可直接从 `check` 开始。

```sh
python3 Scripts/testflight.py archive "$NEW_ARCHIVE" --build "$BUILD_NUMBER"
python3 Scripts/testflight.py check "$NEW_ARCHIVE"
python3 Scripts/testflight.py upload "$NEW_ARCHIVE"
python3 Scripts/testflight.py status "$NEW_ARCHIVE" --wait
```

上传不会自动更改构建编号。若上传中断，先查询 Apple 处理状态，确认没有重复上传后再重试。脚本不会修改测试组、提交 Beta 审核或提交 App Store 正式审核。已有测试组的自动分发设置仍然适用。

[Apple 团队密钥说明](https://developer.apple.com/help/app-store-connect/get-started/app-store-connect-api/) · [构建上传](https://developer.apple.com/help/app-store-connect/manage-builds/upload-builds/) · [云管理的证书](https://developer.apple.com/help/account/certificates/cloud-managed-certificates/)
