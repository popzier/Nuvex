import SwiftUI

/// Shared by the iPhone settings screen and the Mac menu bar app.
struct LicenseLibrary: View {
    let catalog: [ModelSpec]

    var body: some View {
        List {
            Section {
                ForEach(catalog) { model in
                    NavigationLink {
                        ModelLicenseView(model: model)
                    } label: {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(model.title).font(.headline)
                            Text(model.attribution).font(.caption).foregroundStyle(.secondary)
                        }.padding(.vertical, 3)
                    }
                }
                if catalog.isEmpty {
                    Text("无法读取模型清单。").foregroundStyle(.secondary)
                }
                LicenseLink("Apache License 2.0", file: "Apache-2.0.txt")
            } header: {
                Text("iPhone 可下载模型")
            } footer: {
                Text("安装包不含模型权重。手动导入或通过 Mac 共享的模型可能采用其他许可，请按实际来源核对。")
            }

            Section("应用与开源组件") {
                #if os(macOS)
                LicenseLink("Nuvex Mac", file: "Nuvex-LICENSE.txt", license: "MIT")
                #else
                LicenseLink("Nuvex", file: "LICENSE", license: "MIT")
                #endif
                LicenseLink("llama.cpp", file: "llama-LICENSE.txt", license: "MIT")
                #if os(iOS)
                LicenseLink("Pi Agent", file: "Pi-LICENSE.txt", license: "MIT")
                LicenseLink("TypeBox", file: "TypeBox-LICENSE.txt", license: "MIT")
                LicenseLink("Three.js", file: "three/LICENSE", license: "MIT")
                #endif
            }

            #if os(iOS)
            Section("Three.js 字体资源") {
                LicenseLink("MgOpen", file: "three/examples/fonts/LICENSE")
                LicenseLink("Droid 字体声明", file: "three/examples/fonts/droid/NOTICE", license: "Apache-2.0")
                LicenseLink("Kenney Fonts", file: "three/examples/fonts/ttf/README.md", license: "CC0-1.0")
            }
            #endif
        }
        .navigationTitle("开源许可与模型声明")
    }
}

struct ModelLicenseView: View {
    let model: ModelSpec

    var body: some View {
        List {
            Section("原始模型") {
                Link(model.baseModel.path.trimmingCharacters(in: CharacterSet(charactersIn: "/")),
                     destination: model.baseModel)
                LicenseLink("许可全文", file: "Apache-2.0.txt", license: model.license)
            }
            Section {
                Text(model.modification)
                ForEach(model.files, id: \.name) { file in
                    VStack(alignment: .leading, spacing: 6) {
                        Text(file.publisher).font(.headline)
                        Text(file.name).font(.caption.monospaced()).textSelection(.enabled)
                        Text(file.license).font(.caption).foregroundStyle(.secondary)
                        if let url = file.sourceRevision {
                            Link("在 \(file.sourceName) 查看来源 ↗", destination: url)
                        }
                    }.padding(.vertical, 4)
                }
            } header: {
                Text("量化文件 · \(model.quant)")
            } footer: {
                Text("许可全文可离线阅读。打开来源链接将访问第三方网站。模型名称仅用于标明来源。")
            }
        }
        .navigationTitle(model.title)
    }
}

private struct LicenseLink: View {
    let title: String
    let file: String
    let license: String?

    init(_ title: String, file: String, license: String? = nil) {
        self.title = title
        self.file = file
        self.license = license
    }

    var body: some View {
        NavigationLink {
            ScrollView {
                if let url = Bundle.main.resourceURL?.appendingPathComponent(file),
                   let content = try? String(contentsOf: url, encoding: .utf8) {
                    Text(verbatim: content)
                        .font(.callout)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding()
                } else {
                    Text("无法读取许可文件 \(file)").padding()
                }
            }
            .navigationTitle(title)
        } label: {
            HStack {
                Text(title)
                if let license {
                    Spacer()
                    Text(license).foregroundStyle(.secondary)
                }
            }
        }
    }
}
