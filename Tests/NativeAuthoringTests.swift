import Foundation

struct LocalFailure: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

@main struct NativeAuthoringTests {
    @MainActor static func main() async throws {
        let root = URL(fileURLWithPath:ProcessInfo.processInfo.environment["NUVEX_TEST_TEMP"] ?? NSTemporaryDirectory()).appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at:root) }
        let id = UUID(); let project = try CodingWorkspace(id:id,base:root)
        try MiniApp(id:id,name:"行为检查",icon:"").save(in:project)
        try project.changeStorage("set",key:"state",value:#"{"input":"7","saved":"原数据"}"#)
        let storage = try project.storedValues()
        let button = """
        const input=State('input','');const output=State('output','');
        function render(){return VStack({children:[
          TextField('数字',{value:input.value,onChange:v=>input.value=v}),Text(output.value),
          Button('转换',{onTap:()=>output.value=Number(input.value)*2+1})
        ]})}
        """
        _ = try await NativeScript.validate(button,project:project)
        var rejected = false
        do { _ = try await NativeScript.validateGenerated(button,project:project,request:"输入数字后实时显示两倍加一，不需要点击按钮") }
        catch { rejected = error.localizedDescription.contains("实时") }
        precondition(rejected,"可运行但不实时的程序必须被拒绝")
        precondition((try? project.storedValues())==storage,"探测不得写入运行数据")
        let live = """
        const input=State('input','');
        function render(){return VStack({children:[
          TextField('数字',{value:input.value,onChange:v=>input.value=v}),Text(Number(input.value)*2+1)
        ]})}
        """
        let initial = try await NativeScript.validateGenerated(live,project:project,request:"输入数字后实时显示两倍加一")
        precondition(initial.root.children.last?.text=="15","应返回原始帧，不返回探测状态")
        precondition((try? project.storedValues())==storage)
        let ratio = """
        const amount=State('amount','');const people=State('people','1');
        function render(){return VStack({children:[
          TextField('金额',{value:amount.value,onChange:v=>amount.value=v}),
          TextField('人数',{value:people.value,onChange:v=>people.value=v}),
          Text(Number(amount.value)/Number(people.value))
        ]})}
        """
        _ = try await NativeScript.validateGenerated(ratio,project:project,request:"输入金额和人数，实时显示分摊金额")
        let badSave = """
        const draft=State('draft','');const show=State('show',false);
        function render(){return VStack({children:[TextField('草稿',{value:draft.value,onChange:v=>draft.value=v}),
          Button('保存',{onTap:()=>show.value=true}),Text(show.value?draft.value:'')
        ]})}
        """
        rejected = false
        do { _ = try await NativeScript.validateGenerated(badSave,project:project,request:"编辑草稿，点击保存才更新保存内容") }
        catch { rejected = error.localizedDescription.contains("草稿") }
        precondition(rejected,"草稿不得覆盖已保存内容")
        let goodSave = """
        const draft=State('draft','');const saved=State('saved','');
        function render(){return VStack({children:[TextField('草稿',{value:draft.value,onChange:v=>draft.value=v}),
          Button('保存',{onTap:()=>saved.value=draft.value}),Text(saved.value)
        ]})}
        """
        _ = try await NativeScript.validateGenerated(goodSave,project:project,request:"编辑草稿，点击保存才更新保存内容")
        precondition((try? project.storedValues())==storage)
        _ = try await NativeScript.validateGenerated(live,project:project,request:"输入草稿后实时显示并自动保存，不提供按钮")
        _ = try await NativeScript.validateGenerated(button,project:project,request:"输入数字，点击转换按钮再显示结果")
        let walk = try String(contentsOfFile:"Docs/Examples/WalkLog.js",encoding:.utf8)
        let demo = try await NativeScript.validate(walk,project:project)
        precondition(demo.bar?.children.count == 2 && demo.request == nil && demo.wake == nil)
        for call in ["Timer.setInterval(()=>{},1000)", "Photo.pick()", "Location.current()",
                     "Notification.schedule({id:'x',title:'x',seconds:30})", "HTTP.post('https://fixture.invalid',{})"] {
            let unsafe = "function render(){" + call + ";return Text('no')}"
            let result = try? await NativeScript.validate(unsafe,project:project)
            precondition(result == nil,"服务必须由事件发起")
        }
        precondition((try? project.storedValues())==storage)
        let probe = try await NativeScript.validateInteractions(live,project:project)
        precondition(probe.events == 1)
        let broken = "function render(){return Button('触发',()=>missingFunction())}"
        let probeError = try? await NativeScript.validateInteractions(broken,project:project)
        precondition(probeError == nil)
        let handled = "function render(){return Button('获取',async()=>{try{await HTTP.get('https://fixture.invalid')}catch(e){}})}"
        let serviceProbe = try await NativeScript.validateInteractions(handled,project:project)
        precondition(serviceProbe.requests == 1)
        let unhandled = "function render(){return Button('获取',async()=>await HTTP.get('https://fixture.invalid'))}"
        let unhandledResult = try? await NativeScript.validateInteractions(unhandled,project:project)
        precondition(unhandledResult == nil)
        precondition((try? project.storedValues())==storage)
        let reset = "const x=State('x',0);x.value=0;function render(){return Button('改变',()=>x.value=1)}"
        let lost = try? await NativeScript.validateInteractions(reset,project:project)
        precondition(lost == nil,"必须检测重启覆盖已保存数据")
        print("PASS: isolated interaction probes, event exceptions, service denial")
        let gameDoc = try String(contentsOfFile:"Apps/iOS/AgentSkills/native-game-sdk/references/gameplay.md",encoding:.utf8)
        let gameCode = gameDoc.components(separatedBy:"```js")[1].components(separatedBy:"```")[0]
        _ = try await NativeScript.validateGenerated(gameCode,project:project,request:"创建井字棋游戏")
        _ = try await NativeScript.validateInteractions(gameCode,project:project)
        precondition((try? project.storedValues())==storage)
        print("PASS: game skill example and native interactions")
        print("PASS: WalkLog, service isolation")
        print("PASS: live behavior rejection, derived render, multiple inputs, save isolation, explicit submit, original frame and storage preservation")
    }
}
