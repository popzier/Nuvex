# 游戏项目运行环境

## 项目与入口

运行环境为 WKWebView，入口 index.html。支持标准 DOM、CSS、ES modules、Canvas、WebGL、requestAnimationFrame、Pointer Events 和 localStorage。文件可以拆分到 src、assets、vendor 等目录。Three.js 0.180.0 随宿主离线打包，包含官方 examples/jsm addons。engine 目录是只读引擎路径。相对路径从当前模块或页面解析。

项目内可以包含 package.json，手机不会执行 npm install 或 Node 构建脚本。需要其他库时，将浏览器版本保存为本地模块并相对 import。移动设备使用 Three.js 的 WebGLRenderer。

主页面未提供 importmap 时，宿主会在 head 中提供常用映射，包括：

```json
{"imports":{"three":"/engine/build/three.module.min.js","three/addons/":"/engine/examples/jsm/"}}
```

如需自定义 importmap，将以上映射合入自己的 importmap。外部 HTTPS 模块与资源目前不可直接加载。导入到当前项目的模型、纹理和字体可正常使用。

```js
import * as THREE from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {createWorld} from './src/world.js'
```

## 项目工具

- list_files 列出项目文件。
- read_file 按 path 读取文本，支持 startLine、lineCount 分段读取大文件，也可读取 engine 下的引擎或 addon 源码。
- write_file、edit_file 写入或精确修改文本，可创建目录和多个模块。
- write_asset 通过 path 和 base64 写入二进制资源。
- delete_file 移除当前项目文件。
- run_game 加载当前项目，报告模块、脚本错误及 WebGL/动画帧检测结果。创作时必须提供 script，内容是在浏览器中执行的异步 JavaScript 函数体，支持 await 和 return，用标准 DOM 或游戏模块的导出方法验证用户要求的实际玩法、规则和交互，返回 {passed:true,...检查证据}；返回失败、没有明确的 passed:true 或抛出异常均不能发布。只检测 canvas、标题或“能够渲染”不足以证明用户所需的游戏已完成。自检隔离存档并有超时，修复后可以再次运行。

例如游戏自行导出重置和读分数函数后，可调用：

```json
{"tool":"run_game","arguments":{"script":"const game=await import('./main.js'); game.reset(); return {passed:game.getScore()===0};"}}
```
- read_skill 读取 native-game-sdk 的运行说明。

index.html 是游戏入口。游戏脚本由页面的 script type="module" 加载；普通 script、CSS 和资源使用标准链接。对 3D 游戏，run_game 会检查实际 WebGL 绘制，并可尝试点击标准开始按钮。按需渲染和连续动画都可使用。运行检查不能替代完整关卡验收，生成时仍需处理开始、结束、重开、输入和存档逻辑。

## 三维画面与输入

独立运行时游戏铺满屏幕，宿主不显示导航栏或状态栏，右上角安全区内保留 44 pt 的退出按钮。画布可覆盖整个视口，HUD、文字和交互控件使用 CSS env(safe-area-inset-top/right/bottom/left) 避让灵动岛和 Home 指示条，并为右上角退出按钮留出空间。页面使用 viewport-fit=cover，不要重复绘制宿主导航栏。

创建场景、摄像机、灯光和渲染器，按画布实际尺寸设置宽高与 camera.aspect，在 resize 时更新。使用 requestAnimationFrame 推进动画，使用真实 delta time 控制运动速度。移动端像素比可以限制在 2 左右，避免无必要的高分辨率。

玩法和画面按用户需求实现。可以使用网格、材质、纹理、阴影、骨骼动画、Raycaster、OrbitControls、GLTFLoader 等 Three.js 能力。物理或其他库可以作为本地浏览器模块引入。触屏交互使用 Pointer Events，拖动时可用 pointer capture，画布按需要设置 touch-action。以页面坐标和画布 getBoundingClientRect 换算射线输入，避免写死屏幕尺寸。

## 存档与生命周期

localStorage 的键值由宿主按游戏隔离并保存在本机，退出后恢复。使用 JSON.stringify/parse 存对象，读取时处理空值与旧版本。游戏只能读取自身工作区和内置引擎，拿不到宿主模型密钥。关闭游戏会销毁 WebView；进入后台时可监听 visibilitychange 暂停和保存进度。重新打开时重建渲染资源。

run_game 使用隔离的存储副本，验证期间不会覆盖用户进度。模型编辑在独立草稿中进行，运行检查通过后发布，失败时保持原项目。宿主保留写入前的文件版本，代码编辑界面可选择项目中的不同文本文件。游戏界面由游戏自行实现，不需要重复宿主导航栏。
