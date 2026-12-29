// @icon drop.fill blue
const records = State("records", [])
const kind = State("kind", "水")
const cups = State("cups", 1)
const note = State("note", "")
let day = Date.now()

function key(timestamp) {
  const date = new Date(timestamp)
  return [date.getFullYear(), date.getMonth() + 1, date.getDate()].join("/")
}

function save() {
  records.value.push({day: key(day), kind: kind.value, ml: cups.value * 250, note: note.value.trim()})
  cups.value = 1
  note.value = ""
}

function render() {
  const totals = {}
  for (const record of records.value) {
    totals[record.day] = (totals[record.day] || 0) + record.ml
  }
  const week = Array.from({length: 7}, (_, i) => {
    const d = new Date(day)
    d.setDate(d.getDate() + i - 6)
    return {label: String(d.getDate()) + "日", value: totals[key(d)] || 0}
  })
  const entries = records.value.filter(r => r.day === key(day))
  return VStack({align: "leading", children: [
    Card([
      Chart("近七天饮品总量（毫升）", {style: "bar", data: week}),
      Text("所选日期共 " + week[6].value + " 毫升", {font: "headline"})
    ]),
    Card([
      DatePicker("记录日期", {value: day, onChange: v => day = v}),
      Picker("饮品", {options: ["水", "茶", "咖啡"], style: "segmented",
                     value: kind.value, onChange: v => kind.value = v}),
      Stepper("杯数", {min: 1, max: 12, value: cups.value, onChange: v => cups.value = v}),
      TextEditor("备注（可选）", {value: note.value, onChange: v => note.value = v})
    ]),
    ...entries.slice(-10).reverse().map(r => Row({title: r.kind, value: r.ml + " 毫升",
      subtitle: r.note, symbol: "drop.fill", color: "blue"})),
    ActionBar([Button("记录 " + cups.value * 250 + " 毫升", {onTap: save, symbol: "plus"})])
  ]})
}
