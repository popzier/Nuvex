import XCTest
final class GameExperienceUITests: XCTestCase {
    func testPlayThreeGame() throws {
        continueAfterFailure = false
        let app = XCUIApplication(bundleIdentifier:"com.example.Nuvex")
        app.launch()
        let create = app.buttons["library.create"].firstMatch
        XCTAssertTrue(create.waitForExistence(timeout:15))
        create.tap()
        let game = app.buttons["create.game"].firstMatch
        XCTAssertTrue(game.waitForExistence(timeout:8))
        game.tap()
        let play = app.buttons["studio.run"].firstMatch
        XCTAssertTrue(play.waitForExistence(timeout:10))
        play.tap()
        let web = app.webViews.firstMatch
        XCTAssertTrue(web.waitForExistence(timeout:15))
        let reset = web.buttons["重新开始"].firstMatch
        XCTAssertTrue(reset.waitForExistence(timeout:20))
        XCTAssertFalse(app.navigationBars["星光收集"].exists,"游戏运行时不应显示导航栏")
        XCTAssertLessThan(abs(web.frame.minY-app.frame.minY),1,"游戏画面应延伸至屏幕顶部")
        XCTAssertLessThan(abs(web.frame.maxY-app.frame.maxY),1,"游戏画面应延伸至屏幕底部")
        Thread.sleep(forTimeInterval:3)
        let starX = 0.5 + 0.116 * web.frame.height / web.frame.width
        web.coordinate(withNormalizedOffset:CGVector(dx:starX,dy:0.496)).tap()
        let score = web.staticTexts["1"].firstMatch
        XCTAssertTrue(score.waitForExistence(timeout:5),"点击三维星球后应计分")
        let collected = XCTAttachment(screenshot:app.screenshot())
        collected.name="3d-collected-on-iphone";collected.lifetime = .keepAlways;add(collected)
        reset.tap()
        XCTAssertTrue(web.staticTexts["0"].firstMatch.waitForExistence(timeout:5))
        app.buttons["studio.back"].tap()
        app.buttons["studio.back"].tap()
        XCTAssertTrue(app.buttons["library.create"].firstMatch.waitForExistence(timeout:8))
        app.buttons["运行星光收集"].firstMatch.tap()
        XCTAssertTrue(web.staticTexts["最佳 1"].firstMatch.waitForExistence(timeout:15),"重开游戏应保留最高分")
        let ready = XCTAttachment(screenshot:app.screenshot())
        ready.name="3d-ready-to-play-on-iphone";ready.lifetime = .keepAlways;add(ready)
    }
}
