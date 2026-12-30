import XCTest
final class ConversationScrollUITests: XCTestCase {
    func testCreationAttachmentMenu() throws {
        let app = XCUIApplication(bundleIdentifier: "com.example.Nuvex")
        app.launch()
        defer { app.terminate() }
        let conversation = app.tabBars.buttons["对话"]
        XCTAssertTrue(conversation.waitForExistence(timeout: 10))
        conversation.tap()
        app.segmentedControls.buttons["创作"].tap()
        XCTAssertTrue(app.buttons["create.submit"].waitForExistence(timeout: 4))
        app.buttons["chat.attach"].tap()
        XCTAssertTrue(app.buttons["从相册选择"].waitForExistence(timeout: 4))
    }

    func testComposerFocus() throws {
        let app = XCUIApplication(bundleIdentifier: "com.example.Nuvex")
        app.launchEnvironment["NUVEX_SCROLL_CHECK"] = "1"
        app.launch()
        defer { app.terminate() }
        let input = app.descendants(matching: .any)["chat.input"].firstMatch
        let dismiss = app.buttons["收起键盘"]
        XCTAssertTrue(input.waitForExistence(timeout: 10))
        XCTAssertFalse(dismiss.exists)
        input.tap()
        XCTAssertTrue(dismiss.waitForExistence(timeout: 3))
        app.scrollViews.firstMatch.coordinate(withNormalizedOffset: CGVector(dx: 0.02, dy: 0.5)).tap()
        XCTAssertTrue(dismiss.waitForNonExistence(timeout: 3))
        app.buttons["对话操作"].tap()
        app.buttons["开始新对话"].tap()
        XCTAssertTrue(dismiss.waitForExistence(timeout: 3))
        dismiss.tap()
        XCTAssertTrue(dismiss.waitForNonExistence(timeout: 3))
        app.buttons["用三句话介绍你自己"].tap()
        XCTAssertTrue(dismiss.waitForExistence(timeout: 3))
        let keyboard = app.keyboards.firstMatch
        guard keyboard.exists else { return } // Hardware keyboard connected.
        let start = app.scrollViews.firstMatch.coordinate(withNormalizedOffset: CGVector(dx: 0.05, dy: 0.35))
        start.press(forDuration: 0.05, thenDragTo: start.withOffset(CGVector(dx: 0, dy: 40)))
        XCTAssertTrue(keyboard.exists)
        start.press(forDuration: 0.05, thenDragTo: app.coordinate(withNormalizedOffset: CGVector(dx: 0.05, dy: 0.96)))
        XCTAssertTrue(keyboard.waitForNonExistence(timeout: 3))
        XCTAssertFalse(dismiss.exists)
    }

    func testAttachmentMenu() throws {
        let app = XCUIApplication(bundleIdentifier:"com.example.Nuvex")
        app.launchEnvironment["NUVEX_SCROLL_CHECK"] = "1"
        app.launch()
        defer { app.terminate() }
        let button = app.buttons["chat.attach"]
        XCTAssertTrue(button.waitForExistence(timeout: 10))
        button.tap()
        XCTAssertTrue(app.buttons["从相册选择"].waitForExistence(timeout: 4))
    }

    func testReadingDuringStreaming() throws {
        let app = XCUIApplication(bundleIdentifier:"com.example.Nuvex")
        app.launchEnvironment["NUVEX_SCROLL_CHECK"] = "1"
        app.launch()
        defer { app.terminate() }
        let scroll = app.scrollViews.firstMatch
        XCTAssertTrue(scroll.waitForExistence(timeout:15))
        let first = app.staticTexts["历史问题 1"].firstMatch
        for _ in 0..<14 {
            if first.exists && first.isHittable { break }
            scroll.swipeDown(velocity:.fast)
        }
        XCTAssertTrue(first.isHittable,"上滑后应能阅读第一条历史")
        let y = first.frame.minY
        Thread.sleep(forTimeInterval:2)
        XCTAssertTrue(first.isHittable,"流式更新不应拉回底部")
        XCTAssertLessThan(abs(first.frame.minY-y),12,"历史阅读位置应保持稳定")
        let jump = app.buttons["chat.scroll.latest"].firstMatch
        XCTAssertTrue(jump.waitForExistence(timeout:3))
        let historyShot = XCTAttachment(screenshot:app.screenshot())
        historyShot.name="reading-while-streaming"; historyShot.lifetime = .keepAlways; add(historyShot)
        jump.tap()
        XCTAssertTrue(NSPredicate(format:"exists == false").evaluate(with:jump) || !first.isHittable)
        let latestShot = XCTAttachment(screenshot:app.screenshot())
        latestShot.name="back-to-latest"; latestShot.lifetime = .keepAlways; add(latestShot)
    }
}
