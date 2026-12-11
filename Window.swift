import Cocoa
import WebKit

struct WorkerReply: Codable {
    let text: String?
    let error: String?
}

class WindowController: NSObject, NSApplicationDelegate, WKScriptMessageHandler {
    var window: NSWindow!
    var web: WKWebView!
    let worker = Process()
    let input = Pipe()
    let output = Pipe()
    var busy = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        let config = WKWebViewConfiguration()
        config.userContentController.add(self, name: "generate")
        web = WKWebView(frame: .zero, configuration: config)
        let script = URL(fileURLWithPath: CommandLine.arguments[2])
        let page = script.deletingLastPathComponent().appendingPathComponent("window.html")
        web.loadFileURL(page, allowingReadAccessTo: page)
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 850, height: 670),
                          styleMask: [.titled, .resizable, .closable, .miniaturizable],
                          backing: .buffered, defer: false)
        window.appearance = NSAppearance(named: .darkAqua)
        window.title = "Shakesphere GPT"
        window.contentMinSize = NSSize(width: 420, height: 430)
        window.contentView = web
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        worker.executableURL = URL(fileURLWithPath: CommandLine.arguments[1])
        worker.arguments = [script.path, "--worker"]
        worker.standardInput = input
        worker.standardOutput = output
    }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.frameInfo.isMainFrame, !busy,
              let count = message.body as? Int, count > 0 else { return }
        busy = true
        DispatchQueue.global(qos: .userInitiated).async {
            let reply: WorkerReply
            do {
                if self.worker.processIdentifier == 0 { try self.worker.run() }
                guard self.worker.isRunning else { throw CocoaError(.fileReadUnknown) }
                try self.input.fileHandleForWriting.write(contentsOf: Data("\(count)\n".utf8))
                var data = Data()
                while data.last != 10 {
                    let chunk = self.output.fileHandleForReading.availableData
                    guard !chunk.isEmpty else { throw CocoaError(.fileReadUnknown) }
                    data.append(chunk)
                }
                reply = try JSONDecoder().decode(WorkerReply.self, from: data)
            } catch {
                reply = WorkerReply(text: nil, error: "Generation failed. " + error.localizedDescription)
            }
            DispatchQueue.main.async {
                self.busy = false
                self.web.callAsyncJavaScript("finish(reply)", arguments: ["reply": [
                    "text": reply.text as Any? ?? NSNull(), "error": reply.error as Any? ?? NSNull()
                ]], in: nil, in: .page, completionHandler: nil)
            }
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ notification: Notification) {
        if worker.isRunning { worker.terminate() }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let delegate = WindowController()
app.delegate = delegate
app.run()
