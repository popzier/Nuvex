// @icon figure.walk teal
const draft = State("walkDraft", {title:"", photo:"", seconds:0})
const endpoint = State("walkEndpoint", "")
let ticker, start, message = "", places = [], offset = 0

function toggleClock() {
  if (ticker) {
    Timer.clear(ticker)
    ticker = undefined
  } else {
    start = Date.now() - draft.value.seconds * 1000
    ticker = Timer.setInterval(() => {
      draft.value.seconds = Math.floor((Date.now() - start) / 1000)
    }, 1000)
  }
}

function run(fn) {
  return async () => {
    message = ""
    try { await fn() } catch (error) { message = error.message }
  }
}

async function parks() {
  places = []
  const center = await Location.current()
  places = await Location.nearby("公园", center)
  if (!places.length) message = "没有找到公园，可以直接填写地点。"
}

function save() {
  const entry = draft.value
  const time = Date.now()
  Storage.put("walks", {id:String(time), time, title:entry.title.trim(), seconds:entry.seconds, photo:entry.photo})
  draft.value = {title:"", photo:"", seconds:0}
  places = []
  message = ""
  offset = 0
  Navigation.push("散步记录")
}

function status() {
  return message ? Text(message, {color:"secondary"}) : null
}

function home() {
  const entry = draft.value
  return VStack({align:"leading",children:[
    Hero({title:"本次散步",value:Math.floor(entry.seconds/60)+" 分 "+entry.seconds%60+" 秒",symbol:"figure.walk",color:"teal"}),
    Card([
      TextField("散步地点",{value:entry.title,onChange:v=>entry.title=v}),
      Row({title:"查找附近公园",symbol:"map",onTap:run(parks)}),
      ...places.slice(0,4).map(p=>Button(p.name,{style:"secondary",onTap:()=>{entry.title=p.name;places=[]}}))
    ]),
    Card([
      entry.photo ? Photo.image(entry.photo) : null,
      Row({title:"选择照片",symbol:"photo",onTap:run(async()=>{entry.photo=await Photo.pick()})}),
      Row({title:"拍照",symbol:"camera",onTap:run(async()=>{entry.photo=await Photo.capture()})})
    ]),
    Card([
      Row({title:"每天 18:00 提醒",symbol:"bell",onTap:run(async()=>{
        await Notification.schedule({id:"walk",title:"出去走走",hour:18,minute:0})
        message="已设置每日提醒"
      })}),
      Row({title:"取消提醒",symbol:"bell.slash",onTap:run(async()=>{
        await Notification.cancel("walk")
        message="已取消提醒"
      })}),
      Row({title:"散步记录",symbol:"clock",onTap:()=>{message="";offset=0;Navigation.push("散步记录")}})
    ]),
    status(),
    ActionBar([
      Button(ticker?"暂停":"开始",{onTap:toggleClock}),
      Button("保存",{style:"secondary",disabled:!!ticker || !entry.title.trim(),onTap:save})
    ])
  ]})
}

function historyPage() {
  const entries = Storage.query("walks",{orderBy:"time",desc:true,offset,limit:6})
  return VStack({align:"leading",children:[
    Text("可选同步只提交时间和时长，不上传照片或地点。",{font:"caption"}),
    TextField("自己的 HTTPS 接口",{value:endpoint.value,onChange:v=>endpoint.value=v}),
    status(),
    entries.length ? null : Text("还没有散步记录"),
    ...entries.slice(0,5).map(r=>Card([
      Text(r.title,{font:"headline"}),
      Text(new Date(r.time).toLocaleDateString()+" · "+r.seconds+" 秒"),
      r.photo ? Photo.image(r.photo) : null,
      Button("提交时长",{style:"secondary",disabled:!endpoint.value.trim(),onTap:run(async()=>{
        await HTTP.post(endpoint.value.trim(),{time:r.time,seconds:r.seconds})
        message="已提交 "+r.seconds+" 秒"
      })})
    ])),
    HStack([
      Button("上一页",{disabled:offset===0,onTap:()=>offset-=5}),
      Button("下一页",{disabled:entries.length<=5,onTap:()=>offset+=5})
    ])
  ]})
}

function render() {
  return Navigation({home,"散步记录":historyPage})
}
