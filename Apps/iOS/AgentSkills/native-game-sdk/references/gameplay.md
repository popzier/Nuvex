<!-- sdk game | core design | 游戏 game 井字棋 扫雷 翻牌 问答 反应 棋盘 计分 回合 -->
## 游戏状态与规则

用 State 保存棋盘、当前玩家、关卡和最高分。游戏结束标志尽量根据棋盘或进度推导，避免保存互相矛盾的副本。只在事件中改变状态。重新开始只重置本局，除非用户要求清除历史。序列化数据使用普通对象、数组、数值和字符串。

先实现用户指定的规则、有效输入和结束条件。结束后禁止继续落子或计分，重开后恢复可操作状态。自动对手应遵循相同规则，不得凭空宣称 AI 联网对手已可用。

## 棋盘与交互

VStack 组织行，HStack 组织每行格子，Button 接收点击。Grid 当前固定为两列，三乘三棋盘需自行组合三行 HStack。按钮 disabled 可禁用无效输入。Text、Icon 展示标记，Row、Metric 可展示分数。不要使用 position、offset、Canvas 或自定义手势等未提供的属性来模拟引擎。

以下井字棋示例展示回合、胜负、禁用和重开。它是语法与规则示例，创作其他游戏时按用户需求改写。

```js
const board = State("ttt_board", Array(9).fill(""))
const player = State("ttt_player", "X")
const lines = [[0,1,2],[3,4,5],[6,7,8],[0,3,6],[1,4,7],[2,5,8],[0,4,8],[2,4,6]]
function winner() {
  for (const [a,b,c] of lines) {
    if (board.value[a] && board.value[a] === board.value[b] && board.value[a] === board.value[c]) return board.value[a]
  }
  return ""
}
function move(i) {
  if (winner() || board.value[i]) return
  board.value[i] = player.value
  player.value = player.value === "X" ? "O" : "X"
}
function render() {
  const win = winner(), draw = !win && board.value.every(Boolean)
  return VStack([
    Text(win ? win + " 获胜" : draw ? "平局" : "轮到 " + player.value, {font:"title"}),
    ...[0,1,2].map(row => HStack([0,1,2].map(col => {
      const i = row * 3 + col
      return Button(board.value[i] || "·", {disabled:!!win || !!board.value[i], onTap:()=>move(i)})
    }))),
    ActionBar([Button("重新开始",()=>{board.value=Array(9).fill("");player.value="X"})])
  ])
}
```

<!-- sdk gametime | game timer | 倒计时 限时 暂停 反应 番茄钟 -->
## 游戏计时

Timer 的接口和范围见 timer 章节。只在开始事件中创建计时器，并在暂停、结束或再次开始时清理旧 ID。ID 用普通变量保存。游戏时钟用 Date.now() 与截止时间计算，避免把回调次数当作真实经过时间。

前台计时器在请求服务、进入后台时不会持续执行回调，退出应用会清理。需要恢复的关卡和剩余时间用 State 保存，重新进入后由用户继续开始。计时结束只结算一次，暂停时不接受会改变本局结果的输入。不要在 render 或脚本顶层启动计时器。
