const State = (key, initial) => {
  if (!Object.hasOwn(data,key)) data[key] = initial;
  return {get value(){return data[key]},set value(v){data[key]=v}};
};
const stack = type => (opts={}) => ({type,...(Array.isArray(opts)?{children:opts}:opts)});
const label = type => (text,opts={}) => ({type,text,...(typeof opts==='function'?{onTap:opts}:opts)});
const Hero=stack('Hero'), Row=stack('Row'), Metric=stack('Metric'), Grid=stack('Grid');
const VStack=stack('VStack'), HStack=stack('HStack'), ZStack=stack('ZStack'),
  ActionBar=stack('ActionBar'), Card=stack('Card'), List=stack('List'), ScrollView=stack('ScrollView'),
  Divider=stack('Divider'), Spacer=stack('Spacer'), Text=label('Text'),
  Icon=label('Icon'), Button=label('Button'), TextField=label('TextField'),
  Toggle=label('Toggle'), Slider=stack('Slider'), ProgressView=stack('ProgressView');
const Picker=label('Picker'), DatePicker=label('DatePicker'), Stepper=label('Stepper'),
  TextEditor=label('TextEditor'), Chart=label('Chart');
function controlProps(n) {
  switch (n.type) {
    case 'Picker': {
      const a=n.options;
      if (!Array.isArray(a) || !a.length || a.length>100 ||
          Array.from(a).some(x=>typeof x!=='string' || !x.trim()) || new Set(a).size!==a.length)
        throw Error("Picker 需要 1 到 100 个不重复的非空字符串选项");
      if (!a.includes(n.value)) throw Error("Picker 的 value 必须是 options 中的一个选项");
      return {options:a};
    }
    case 'DatePicker':
      if (!Number.isFinite(n.value) || n.value < -62135596800000 || n.value > 253402300799999)
        throw Error("DatePicker 需要毫秒时间戳，例如 Date.now()");
      if (n.style && !['date','time','datetime'].includes(n.style))
        throw Error("DatePicker 支持 date、time 或 datetime");
      break;
    case 'Stepper': {
      const {min=0,max=100,step=1,value}=n;
      if (![min,max,step,value].every(Number.isSafeInteger) || step<=0 || min>=max || value<min || value>max)
        throw Error("Stepper 需要整数，min < max、step > 0 且 value 在范围内");
      return {minimum:min,maximum:max,increment:step};
    }
    case 'Chart':
      if (!Array.isArray(n.data) || n.data.length>366 || (n.style && !['line','bar'].includes(n.style)))
        throw Error("Chart 需要最多 366 个数据点，支持 line 或 bar");
      return {points:Array.from(n.data,p=>{
        if (typeof p?.label!=='string' || !p.label.trim() || !Number.isFinite(p.value) || Math.abs(p.value)>1e15)
          throw Error("Chart 每个点需要非空 label 和有限数值 value（绝对值最多 1e15）");
        return {label:p.label,value:p.value};
      })};
  }
}
// Host requests leave the VM as data only. Promise continuations run on the script queue.
const __bridge = (() => {
  const pages = [{name:"home", params:{}}];
  let pending, failure, active = false, count = 0;
  let serial=0;
  const timers=new Map();
  function timer(fn,ms,repeat) {
    if (!active || typeof fn!=="function" || !Number.isFinite(ms) || ms<100 || ms>86400000 || timers.size>=16)
      throw Error("请在事件中设置计时器，100 至 86400000 毫秒，最多 16 个");
    const id=++serial;
    timers.set(id,{fn,ms,repeat,due:Date.now()+ms});
    return id;
  }
  function tick() {
    const now=Date.now();
    for (const [id,t] of timers) {
      if (t.due>now) continue;
      if (t.repeat) t.due=now+t.ms; else timers.delete(id);
      return t.fn();
    }
  }
  function request(kind, text, system = "", options) {
    if (!active) throw Error("请从事件中调用服务");
    if (pending) throw Error("请等待上一个请求结束");
    if (++count > 8) throw Error("单次操作请求过多");
    if (typeof text !== "string" || !text.trim() || typeof system !== "string")
      throw Error("请求参数无效");
    return new Promise((resolve,reject) => {
      pending = {payload:{kind,text,system,options}, resolve,reject};
    });
  }
  function dispatch(id, input) {
    if (pending && id !== -2) return;
    active = true;
    if (id === -2) {
      const job = pending;
      pending = undefined;
      if (input.error) job.reject(Error(input.error));
      else job.resolve(input.value);
    } else {
      count = 0;
      failure = undefined;
      if (id === -3) Navigation.back();
      else if (id >= 0 || id === -4) {
        const result = id === -4 ? tick() : actions[id](input);
        if (result && typeof result.then === "function")
          Promise.resolve(result).catch(e => {failure = String(e?.message ?? e)});
      }
    }
  }
  function snapshot() {
    active = false;
    const wake=timers.size ? Math.min(...Array.from(timers.values(),t=>t.due)) : undefined;
    return {wake,request:pending?.payload, depth:pages.length, page:pages.at(-1).name, failure};
  }
  return {pages,request,dispatch,snapshot,timer,removeTimer:id=>timers.delete(id)};
})();
const AI = {chat: opts => typeof opts === "string"
  ? __bridge.request("ai",opts) : __bridge.request("ai",opts.prompt,opts.system)};
function parseResponse(text) {
  try { return JSON.parse(text) } catch { return text }
}
const HTTP = {
  get: (url,options) => __bridge.request("http",url,"",options).then(parseResponse),
  post: (url,body,options) => __bridge.request("post",url,JSON.stringify(body),options).then(parseResponse)
};
const Notification = {
  schedule: opts => __bridge.request("notify",JSON.stringify(opts)),
  cancel: id => __bridge.request("cancelNotification",id)
};
const Photo = {
  pick: () => __bridge.request("photo","pick"),
  capture: () => __bridge.request("photo","capture"),
  image: label("PhotoImage")
};
const Location = {
  current: () => __bridge.request("location","current").then(JSON.parse),
  nearby: (query,center) => __bridge.request("nearby",query,JSON.stringify(center)).then(JSON.parse)
};
const Timer = {
  setTimeout: (fn,ms) => __bridge.timer(fn,ms,false),
  setInterval: (fn,ms) => __bridge.timer(fn,ms,true),
  clear: id => __bridge.removeTimer(id)
};
const Storage = (() => {
  const copy = x => JSON.parse(JSON.stringify(x));
  function rows(name) {
    if (typeof name!=="string" || !name.trim() || name.length>80) throw Error("无效集合名");
    return Object.hasOwn(collections,name) ? collections[name] : [];
  }
  function key(id) {
    if (typeof id!=="string" || !id.trim() || id.length>128) throw Error("记录需要字符串 id");
    return id;
  }
  function query(name,{where={},orderBy,desc=false,offset=0,limit=50}={}) {
    if (!Number.isSafeInteger(offset) || offset<0 || !Number.isInteger(limit) || limit<1 || limit>200)
      throw Error("offset 必须是非负整数，limit 必须为 1 到 200");
    const tests=Object.entries(where);
    const result=rows(name).filter(row=>tests.every(([k,v])=>Object.hasOwn(row,k) && row[k]===v));
    if (orderBy) result.sort((a,b)=>{
      const x=a[orderBy], y=b[orderBy];
      return (x<y?-1:x>y?1:0)*(desc?-1:1);
    });
    return copy(result.slice(offset,offset+limit));
  }
  return {
    put(name,record) {
      if (!record || typeof record!=="object" || Array.isArray(record)) throw Error("需要 JSON 记录");
      const row=copy(record), id=key(row.id), list=rows(name);
      const i=list.findIndex(r=>r.id===id);
      if (i<0) list.push(row); else list[i]=row;
      collections[name]=list;
      return id;
    },
    get(name,id) { key(id); return copy(rows(name).find(r=>r.id===id) ?? null) },
    remove(name,id) {
      key(id);
      const list=rows(name), i=list.findIndex(r=>r.id===id);
      if (i<0) return false;
      list.splice(i,1); return true;
    },
    query
  };
})();
function Navigation(routes) {
  const page = __bridge.pages.at(-1);
  if (!Object.hasOwn(routes,page.name) || typeof routes[page.name] !== "function")
    throw Error("找不到页面 " + page.name);
  return routes[page.name](page.params);
}
Navigation.push = (name,params={}) => {
  if (typeof name !== "string" || !name || __bridge.pages.length >= 16) throw Error("无效页面或导航层级过深");
  __bridge.pages.push({name,params});
};
Navigation.back = () => { if (__bridge.pages.length > 1) __bridge.pages.pop() };
Navigation.reset = () => { __bridge.pages.length = 1 };
let actions=[], size=0;
function visit(n,depth=0) {
  if (++size>600 || depth>24) throw Error("界面过大或嵌套过深");
  if (!n || !['Hero','Row','Metric','Grid','VStack','HStack','ZStack','ActionBar','Card','List','ScrollView','Divider','Spacer','Text','Icon','Button','TextField','TextEditor','Picker','DatePicker','Stepper','Toggle','Slider','ProgressView','Chart','PhotoImage'].includes(n.type)) throw Error("无效组件 "+n?.type);
  if (n.type==='ActionBar' && depth!==1) throw Error("ActionBar 必须是根 VStack 的最后一个子节点");
  if (['Hero','Row','Metric'].includes(n.type) && !(n.title ?? n.text)) throw Error(n.type+" 需要 title");
  const fn=n.onTap??n.onChange??n.action;
  if (['Button','TextField','TextEditor','Picker','DatePicker','Stepper','Toggle','Slider'].includes(n.type) && typeof fn!=='function') throw Error(n.type+" 缺少事件函数");
  const dim=v=>Number.isFinite(v)?Math.min(96,Math.max(0,v)):undefined;
  return {...controlProps(n),disabled:n.disabled===true,type:n.type,text:String(n.text??n.title??n.placeholder??''),value:String(n.value??''),
    subtitle:n.subtitle==null?undefined:String(n.subtitle),caption:n.caption==null?undefined:String(n.caption),
    symbol:n.symbol,align:n.align,
    action:fn ? actions.push(fn)-1 : null,spacing:dim(n.spacing),padding:dim(n.padding),
    fontSize:dim(n.fontSize),bold:!!n.bold,font:n.font,style:n.style,color:n.color,
    children:(n.children||[]).flat().filter(x=>x!=null && x!==false).map(c=>visit(c,depth+1))};
}
