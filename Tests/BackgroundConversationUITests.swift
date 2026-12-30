import XCTest

final class BackgroundConversationUITests: XCTestCase {
    func testResponseSurvivesHomeAndReturn() {
        let app = XCUIApplication(bundleIdentifier: "com.example.Nuvex")
        app.launchEnvironment["NUVEX_BACKGROUND_CHECK"] = "1"
        app.launch()
        XCTAssertTrue(app.staticTexts["后台回归测试"].firstMatch.waitForExistence(timeout: 10))
        XCUIDevice.shared.press(.home)
        Thread.sleep(forTimeInterval: 5)
        app.activate()
        XCTAssertTrue(app.staticTexts["后台返回成功"].firstMatch.waitForExistence(timeout: 10))
        XCTAssertEqual(app.staticTexts.matching(identifier: "后台回归测试").count, 1)
        XCTAssertFalse(app.staticTexts["已停止"].exists)
    }
}
