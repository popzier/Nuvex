import XCTest
final class CodeEditorUITests: XCTestCase {
 func testNativeCodeEditor() {
  continueAfterFailure=false
  let app=XCUIApplication(bundleIdentifier:"com.example.Nuvex")
  app.launch()
  app.buttons["library.create"].firstMatch.tap()
  XCTAssertTrue(app.buttons["create.game"].waitForExistence(timeout:8))
  app.buttons["create.game"].tap()
  XCTAssertTrue(app.buttons["studio.more"].waitForExistence(timeout:10))
  app.buttons["studio.more"].tap()
  app.buttons["新建游戏文件"].tap()
  let alert=app.alerts["新建游戏文件"]
  XCTAssertTrue(alert.waitForExistence(timeout:5))
  alert.buttons["创建"].tap()
  let source=app.textViews["studio.source"]
  XCTAssertTrue(source.waitForExistence(timeout:8))
  XCTAssertEqual(source.value as? String,"")
  XCTAssertFalse(app.buttons["studio.save"].isEnabled)
  app.buttons["editor.files"].tap()
  let search=app.searchFields.matching(NSPredicate(format:"placeholderValue == %@","搜索文件或路径")).firstMatch
  XCTAssertTrue(search.waitForExistence(timeout:8));search.tap();search.typeText("new.js")
  let file=app.buttons["editor.file.src/new.js"]
  XCTAssertTrue(file.waitForExistence(timeout:8));file.tap()
  source.coordinate(withNormalizedOffset:CGVector(dx:0.4,dy:0.08)).tap()
  source.typeText("x")
  XCTAssertEqual(source.value as? String,"x")
  XCTAssertTrue(app.buttons["editor.undo"].isEnabled)
  app.buttons["editor.undo"].tap()
  XCTAssertEqual(source.value as? String,"")
  XCTAssertTrue(app.buttons["editor.redo"].isEnabled)
  app.buttons["editor.redo"].tap()
  XCTAssertEqual(source.value as? String,"x")
  app.buttons["editor.undo"].tap()
  source.tap();source.typeText("function run() {\n")
  XCTAssertEqual(source.value as? String,"function run() {\n  ")
  app.buttons["缩进两个空格"].tap()
  source.typeText("return 1;\n}")
  var expected=source.value as? String ?? ""
  XCTAssertEqual(expected,"function run() {\n    return 1;\n    }")
  app.buttons["editor.files"].tap()
  XCTAssertFalse(app.buttons["editor.file.index.html"].isEnabled)
  app.buttons["完成"].tap()
  app.buttons["editor.find"].tap()
  let query=app.searchFields["find.searchField"]
  XCTAssertTrue(query.waitForExistence(timeout:5));query.tap();query.typeText("return 1")
  let replacement=app.textFields["find.replaceField"]
  XCTAssertTrue(replacement.waitForExistence(timeout:5));replacement.tap();replacement.typeText("return 2")
  app.buttons["替换"].firstMatch.tap()
  expected=expected.replacingOccurrences(of:"return 1",with:"return 2")
  XCTAssertEqual(source.value as? String,expected)
  app.buttons["editor.find"].tap()
  app.buttons["editor.options"].tap()
  app.buttons.matching(NSPredicate(format:"label BEGINSWITH %@","自动换行")).firstMatch.tap()
  XCTAssertEqual(source.value as? String,expected)
  app.buttons["editor.options"].tap()
  app.buttons.matching(NSPredicate(format:"label BEGINSWITH %@","自动换行")).firstMatch.tap()
  XCTAssertEqual(source.value as? String,expected)
  if app.buttons["收起键盘"].firstMatch.exists { app.buttons["收起键盘"].firstMatch.tap() }
  let shot=XCTAttachment(screenshot:app.screenshot());shot.name="native-code-editor";shot.lifetime = .keepAlways;add(shot)
  XCTAssertLessThan(app.buttons["studio.save"].frame.width,200)
  app.buttons["studio.save"].tap()
  XCTAssertTrue(app.webViews.buttons["重新开始"].firstMatch.waitForExistence(timeout:12))
  app.buttons["studio.run"].tap()
  XCTAssertTrue(app.webViews.buttons["重新开始"].firstMatch.waitForExistence(timeout:12))
  let web=app.webViews.firstMatch
  let starX=0.5+0.116*web.frame.height/web.frame.width
  web.coordinate(withNormalizedOffset:CGVector(dx:starX,dy:0.496)).tap()
  XCTAssertTrue(app.webViews.staticTexts["1"].firstMatch.waitForExistence(timeout:5))
 }
}
