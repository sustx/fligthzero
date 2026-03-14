// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "FlightSim",
    platforms: [
        .macOS(.v13),
    ],
    products: [
        .executable(name: "FlightSim", targets: ["FlightSim"]),
    ],
    targets: [
        .executableTarget(
            name: "FlightSim",
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalKit"),
                .linkedFramework("QuartzCore"),
            ]
        ),
    ]
)
