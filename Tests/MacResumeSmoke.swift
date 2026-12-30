import Foundation
import Network
import Security

@MainActor final class ResumeFixture {
    var clients = [LANRequest]()
    var jobs = [UUID:LANRequest]()
    var signals = [UUID:StopSignal]()
    var starts = 0
    var cancelled = Set<UUID>()
    var task: Task<MacReply,Error>?
    let token = LAN.secret()

    func accept(_ connection: NWConnection) {
        let client = LANRequest(connection)
        clients.append(client)
        client.route = { [weak self, weak client] route,auth,body in
            guard let self, let client, auth == self.token, let id=body.requestID else { client?.close(); return }
            if route == "/result", let job=self.jobs[id] {
                client.reply(job.snapshot(model:"fixture"));return
            }
            if route == "/cancel" {
                self.cancelled.insert(id);self.signals[id]?.stop()
                client.reply(MacReply(requestID:id,pending:false));return
            }
            guard route == "/generate" else { client.reply(MacReply(error:"unknown"),404);return }
            self.starts += 1
            let stop=StopSignal();client.stop=stop
            client.retainedRequestID=id
            self.jobs[id]=client;self.signals[id]=stop
            client.beginStream();client.progress("generating","Hello")
            if body.prompt == "cancel" { return }
            DispatchQueue.main.asyncAfter(deadline:.now()+0.15) { client.close() }
            DispatchQueue.main.asyncAfter(deadline:.now()+0.3) {
                client.reply(MacReply(model:"fixture",text:"Hello world"))
            }
        }
        client.start()
    }
}

@main struct MacResumeSmoke {
    @MainActor static func main() async {
        do {
            guard let ip=LAN.addresses().first else { throw LocalFailure("No private LAN address") }
            let (identity,pin)=try LAN.identity()
            let tls=NWProtocolTLS.Options()
            sec_protocol_options_set_local_identity(tls.securityProtocolOptions,sec_identity_create(identity)!)
            sec_protocol_options_set_min_tls_protocol_version(tls.securityProtocolOptions,.TLSv12)
            let params=NWParameters(tls:tls,tcp:NWProtocolTCP.Options())
            params.requiredLocalEndpoint = .hostPort(host:NWEndpoint.Host(ip),port:19470)
            let listener=try NWListener(using:params)
            let fixture=ResumeFixture()
            listener.newConnectionHandler={ connection in MainActor.assumeIsolated { fixture.accept(connection) } }
            listener.start(queue:.main)
            defer { listener.cancel();fixture.clients.forEach{$0.close()} }
            try await Task.sleep(for:.milliseconds(200))
            let client=MacClient(MacAddress(host:ip,port:19470,pin:pin)),id=UUID()
            let reply=try await client.send(.generate,token:fixture.token,body:MacCall(model:"fixture",prompt:"resume",stream:true,requestID:id))
            guard reply.text=="Hello world",fixture.starts==1,fixture.signals[id]?.stopped==false else { throw LocalFailure("Resume restarted or cancelled inference") }
            let cached=try await client.send(.result,token:fixture.token,body:MacCall(requestID:id))
            guard cached.text==reply.text,cached.pending==false else { throw LocalFailure("Result not retained") }
            let stopID=UUID()
            fixture.task=Task {
                try await client.send(.generate,token:fixture.token,body:MacCall(model:"fixture",prompt:"cancel",stream:true,requestID:stopID)) { _,_ in fixture.task?.cancel() }
            }
            do { _=try await fixture.task?.value;throw LocalFailure("Cancellation not delivered") } catch is CancellationError {}
            for _ in 0..<100 {
                if fixture.cancelled.contains(stopID) { break }
                try await Task.sleep(for:.milliseconds(20))
            }
            guard fixture.cancelled.contains(stopID),fixture.signals[stopID]?.stopped==true else { throw LocalFailure("Explicit cancellation did not reach Mac") }
            print("PASS disconnect/resume, exactly-once generation, retained result and explicit cancellation")
        } catch { print("FAIL",error.localizedDescription);exit(1) }
    }
}
