import AppKit
import CoreGraphics
import Foundation
import Metal
import MetalKit
import QuartzCore
import simd

@inline(__always)
private func clamp(_ value: Float, min minValue: Float, max maxValue: Float) -> Float {
    Swift.max(minValue, Swift.min(maxValue, value))
}

@inline(__always)
private func smoothstep(_ edge0: Float, _ edge1: Float, _ x: Float) -> Float {
    guard edge0 != edge1 else { return x < edge0 ? 0 : 1 }
    let t = clamp((x - edge0) / (edge1 - edge0), min: 0, max: 1)
    return t * t * (3 - 2 * t)
}

extension simd_float4x4 {
    static let identity = matrix_identity_float4x4

    static func perspectiveRightHand(
        fovyRadians: Float,
        aspectRatio: Float,
        nearZ: Float,
        farZ: Float
    ) -> simd_float4x4 {
        let yScale = 1 / tan(fovyRadians * 0.5)
        let xScale = yScale / aspectRatio
        let zRange = farZ - nearZ
        let zScale = -(farZ + nearZ) / zRange
        let wzScale = -2 * farZ * nearZ / zRange

        return simd_float4x4(
            SIMD4<Float>(xScale, 0, 0, 0),
            SIMD4<Float>(0, yScale, 0, 0),
            SIMD4<Float>(0, 0, zScale, -1),
            SIMD4<Float>(0, 0, wzScale, 0)
        )
    }

    static func lookAt(
        eye: SIMD3<Float>,
        center: SIMD3<Float>,
        up: SIMD3<Float>
    ) -> simd_float4x4 {
        let z = simd_normalize(eye - center)
        let x = simd_normalize(simd_cross(up, z))
        let y = simd_cross(z, x)

        return simd_float4x4(
            SIMD4<Float>(x.x, y.x, z.x, 0),
            SIMD4<Float>(x.y, y.y, z.y, 0),
            SIMD4<Float>(x.z, y.z, z.z, 0),
            SIMD4<Float>(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1)
        )
    }
}

private struct Vertex {
    var position: SIMD3<Float>
    var normal: SIMD3<Float>
}

private struct Mesh {
    let vertices: [Vertex]
    let indices: [UInt32]
}

private struct Uniforms {
    var viewProjectionMatrix: simd_float4x4
    var modelMatrix: simd_float4x4
    var cameraPosition: SIMD4<Float>
    var sunDirection: SIMD4<Float>
    var baseColor: SIMD4<Float>
    var params: SIMD4<Float> // x=time, y=fogDensity, z=material kind
}

private struct InputSnapshot {
    var pitch: Float
    var roll: Float
    var yaw: Float
    var throttle: Float
}

private final class FlightInputView: MTKView {
    private let supportedKeys: Set<Character> = ["w", "a", "s", "d", "q", "e"]
    private var pressedKeys = Set<Character>()

    override var acceptsFirstResponder: Bool { true }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        window?.makeFirstResponder(self)
        updateDrawableScale()
    }

    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        updateDrawableScale()
    }

    override func layout() {
        super.layout()
        updateDrawableScale()
    }

    override func keyDown(with event: NSEvent) {
        updatePressedKeys(event: event, isDown: true)
    }

    override func keyUp(with event: NSEvent) {
        updatePressedKeys(event: event, isDown: false)
    }

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        super.mouseDown(with: event)
    }

    func snapshot() -> InputSnapshot {
        let pitch = axis(positive: "w", negative: "s")
        let roll = axis(positive: "d", negative: "a")
        return InputSnapshot(
            pitch: pitch,
            roll: roll,
            yaw: roll * 0.45,
            throttle: axis(positive: "e", negative: "q")
        )
    }

    private func updatePressedKeys(event: NSEvent, isDown: Bool) {
        guard let chars = event.charactersIgnoringModifiers?.lowercased() else { return }
        for key in chars where supportedKeys.contains(key) {
            if isDown {
                pressedKeys.insert(key)
            } else {
                pressedKeys.remove(key)
            }
        }
    }

    private func axis(positive: Character, negative: Character) -> Float {
        let plus: Float = pressedKeys.contains(positive) ? 1 : 0
        let minus: Float = pressedKeys.contains(negative) ? 1 : 0
        return plus - minus
    }

    private func updateDrawableScale() {
        let scale = window?.screen?.backingScaleFactor ?? window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2
        layer?.contentsScale = scale
        drawableSize = CGSize(width: bounds.width * scale, height: bounds.height * scale)
    }
}

private struct FlightSnapshot {
    var position: SIMD3<Float>
    var yaw: Float
    var pitch: Float
    var roll: Float
    var throttle: Float
    var speed: Float
    var verticalSpeed: Float
    var time: Float
    var stallFactor: Float

    var orientation: simd_quatf {
        let yawRotation = simd_quatf(angle: yaw, axis: SIMD3<Float>(0, 1, 0))
        let pitchRotation = simd_quatf(angle: pitch, axis: SIMD3<Float>(1, 0, 0))
        let rollRotation = simd_quatf(angle: roll, axis: SIMD3<Float>(0, 0, 1))
        return yawRotation * pitchRotation * rollRotation
    }

    var forward: SIMD3<Float> {
        orientation.act(SIMD3<Float>(0, 0, -1))
    }

    var up: SIMD3<Float> {
        orientation.act(SIMD3<Float>(0, 1, 0))
    }
}

private final class FlightModel {
    private let stateQueue = DispatchQueue(label: "flightsim.physics.state")
    private let physicsQueue = DispatchQueue(label: "flightsim.physics.loop", qos: .userInitiated)
    private var timer: DispatchSourceTimer?

    private var state = FlightSnapshot(
        position: SIMD3<Float>(0, 55, 220),
        yaw: .pi,
        pitch: -0.07,
        roll: 0,
        throttle: 0.56,
        speed: 80,
        verticalSpeed: 0,
        time: 0,
        stallFactor: 0
    )
    private var input = InputSnapshot(pitch: 0, roll: 0, yaw: 0, throttle: 0)

    init() {
        startPhysicsLoop()
    }

    deinit {
        timer?.setEventHandler {}
        timer?.cancel()
    }

    func setInput(_ input: InputSnapshot) {
        stateQueue.sync {
            self.input = input
        }
    }

    func snapshot() -> FlightSnapshot {
        stateQueue.sync { state }
    }

    private func startPhysicsLoop() {
        let timer = DispatchSource.makeTimerSource(queue: physicsQueue)
        timer.schedule(deadline: .now(), repeating: .milliseconds(4), leeway: .milliseconds(1))
        timer.setEventHandler { [weak self] in
            self?.step(dt: 1.0 / 240.0)
        }
        self.timer = timer
        timer.resume()
    }

    private func step(dt: Float) {
        stateQueue.sync {
            var next = state
            let controls = input
            next.time += dt

            next.pitch += controls.pitch * 0.85 * dt
            next.roll += controls.roll * 1.15 * dt
            next.yaw += (controls.yaw * 0.75 + next.roll * 0.42) * 0.56 * dt

            next.pitch = clamp(next.pitch, min: -1.1, max: 0.95)
            next.roll = clamp(next.roll, min: -1.45, max: 1.45)
            next.throttle = clamp(next.throttle + controls.throttle * 0.32 * dt, min: 0.18, max: 1.0)

            let forward = next.forward
            let horizontalSpeed = max(next.speed * max(cos(next.pitch), 0.12), 6)
            let angleOfAttack = next.pitch - atan2(next.verticalSpeed, horizontalSpeed)
            let stallFactor = smoothstep(0.22, 0.58, abs(angleOfAttack))
            next.stallFactor = stallFactor

            let propEfficiency = clamp(1 - next.speed / 220, min: 0.12, max: 1.0)
            let thrustAccel = 56 * powf(next.throttle, 1.25) * propEfficiency
            let dragAccel = 0.013 * next.speed + 0.00095 * next.speed * next.speed + stallFactor * 6.4
            next.speed += (thrustAccel - dragAccel) * dt
            next.speed = clamp(next.speed, min: 28, max: 230)

            let altitude = max(next.position.y, 0)
            let groundProximity = clamp((35 - altitude) / 35, min: 0, max: 1)
            let groundEffect = 1 + groundProximity * 0.45

            let liftCoeff = (1.1 - stallFactor * 0.86) * max(0.22, cos(next.roll))
            let liftAccel = next.speed * next.speed * 0.00122 * liftCoeff * groundEffect
            let gravity: Float = 9.81
            let bankSink = abs(sin(next.roll)) * 2.8
            let pitchLift = sin(-next.pitch) * 6.4
            var verticalAccel = liftAccel - gravity - bankSink + pitchLift
            verticalAccel -= stallFactor * (6.0 + abs(next.roll) * 2.1)

            next.verticalSpeed += verticalAccel * dt
            next.verticalSpeed *= (0.996 - stallFactor * 0.001)

            let propTorque = next.throttle * (0.11 + (1 - propEfficiency) * 0.09)
            next.roll -= propTorque * dt
            next.yaw += propTorque * 0.8 * dt

            if stallFactor > 0.35, abs(next.roll) > 0.6 {
                let spinDirection: Float = next.roll >= 0 ? 1 : -1
                next.yaw += spinDirection * stallFactor * 1.45 * dt
                next.roll += spinDirection * stallFactor * 0.85 * dt
                next.pitch -= stallFactor * 0.35 * dt
            }

            next.position += forward * next.speed * dt
            next.position.y += next.verticalSpeed * dt

            if next.position.y < 2.8 {
                next.position.y = 2.8
                if next.verticalSpeed < 0 {
                    next.verticalSpeed *= -0.18
                }
                next.pitch = max(next.pitch, -0.08)
                next.speed = max(next.speed * 0.998, 32)
            }

            state = next
        }
    }
}

private final class Renderer: NSObject, MTKViewDelegate {
    var hudUpdate: ((String) -> Void)?

    private weak var inputView: FlightInputView?
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let pipelineState: MTLRenderPipelineState
    private let depthState: MTLDepthStencilState
    private let skyDepthState: MTLDepthStencilState
    private let terrainVertexBuffer: MTLBuffer
    private let terrainIndexBuffer: MTLBuffer
    private let terrainIndexCount: Int
    private let terrainTileSpan: Float
    private let waterVertexBuffer: MTLBuffer
    private let waterIndexBuffer: MTLBuffer
    private let waterIndexCount: Int
    private let skyVertexBuffer: MTLBuffer
    private let skyIndexBuffer: MTLBuffer
    private let skyIndexCount: Int

    private var depthTexture: MTLTexture?
    private var msaaTexture: MTLTexture?
    private var flightModel = FlightModel()
    private var lastFrameTime = CACurrentMediaTime()
    private var smoothedFPS: Float = 120
    private var lastHUDSampleTime: CFTimeInterval = 0

    init?(view: FlightInputView) {
        guard let device = view.device, let commandQueue = device.makeCommandQueue() else {
            return nil
        }

        view.colorPixelFormat = .bgra8Unorm_srgb
        view.depthStencilPixelFormat = .depth32Float
        view.sampleCount = Renderer.preferredSampleCount(for: device)
        view.autoResizeDrawable = true
        if let displayP3 = CGColorSpace(name: CGColorSpace.displayP3) {
            view.colorspace = displayP3
        }

        guard
            let pipelineBundle = Renderer.buildPipeline(
                device: device,
                colorPixelFormat: view.colorPixelFormat,
                depthPixelFormat: view.depthStencilPixelFormat,
                sampleCount: view.sampleCount
            )
        else {
            return nil
        }

        let terrainGridSize = 360
        let terrainSpacing: Float = 32
        let terrain = Renderer.makeTerrainMesh(gridSize: terrainGridSize, spacing: terrainSpacing)
        let water = Renderer.makeWaterMesh(size: 24_000)
        let sky = Renderer.makeSkyMesh(radius: 18_000, segments: 128, rings: 64)

        guard
            let terrainVertexBuffer = device.makeBuffer(
                bytes: terrain.vertices,
                length: terrain.vertices.count * MemoryLayout<Vertex>.stride,
                options: [.storageModeShared]
            ),
            let terrainIndexBuffer = device.makeBuffer(
                bytes: terrain.indices,
                length: terrain.indices.count * MemoryLayout<UInt32>.stride,
                options: [.storageModeShared]
            ),
            let waterVertexBuffer = device.makeBuffer(
                bytes: water.vertices,
                length: water.vertices.count * MemoryLayout<Vertex>.stride,
                options: [.storageModeShared]
            ),
            let waterIndexBuffer = device.makeBuffer(
                bytes: water.indices,
                length: water.indices.count * MemoryLayout<UInt32>.stride,
                options: [.storageModeShared]
            ),
            let skyVertexBuffer = device.makeBuffer(
                bytes: sky.vertices,
                length: sky.vertices.count * MemoryLayout<Vertex>.stride,
                options: [.storageModeShared]
            ),
            let skyIndexBuffer = device.makeBuffer(
                bytes: sky.indices,
                length: sky.indices.count * MemoryLayout<UInt32>.stride,
                options: [.storageModeShared]
            )
        else {
            return nil
        }

        self.inputView = view
        self.device = device
        self.commandQueue = commandQueue
        self.pipelineState = pipelineBundle.pipeline
        self.depthState = pipelineBundle.depth
        self.skyDepthState = pipelineBundle.skyDepth
        self.terrainVertexBuffer = terrainVertexBuffer
        self.terrainIndexBuffer = terrainIndexBuffer
        self.terrainIndexCount = terrain.indices.count
        self.terrainTileSpan = Float(terrainGridSize - 1) * terrainSpacing
        self.waterVertexBuffer = waterVertexBuffer
        self.waterIndexBuffer = waterIndexBuffer
        self.waterIndexCount = water.indices.count
        self.skyVertexBuffer = skyVertexBuffer
        self.skyIndexBuffer = skyIndexBuffer
        self.skyIndexCount = sky.indices.count

        super.init()

        view.preferredFramesPerSecond = 120
        view.enableSetNeedsDisplay = false
        view.isPaused = false
        view.clearColor = MTLClearColor(red: 0.54, green: 0.68, blue: 0.88, alpha: 1)
        view.delegate = self
        resizeAttachments(
            drawableSize: view.drawableSize,
            sampleCount: view.sampleCount,
            colorPixelFormat: view.colorPixelFormat
        )
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        resizeAttachments(
            drawableSize: size,
            sampleCount: view.sampleCount,
            colorPixelFormat: view.colorPixelFormat
        )
    }

    func draw(in view: MTKView) {
        guard
            let inputView,
            let drawable = view.currentDrawable,
            let renderPassDescriptor = view.currentRenderPassDescriptor,
            let commandBuffer = commandQueue.makeCommandBuffer()
        else {
            return
        }

        let now = CACurrentMediaTime()
        var dt = Float(now - lastFrameTime)
        lastFrameTime = now
        dt = clamp(dt, min: 1.0 / 240.0, max: 1.0 / 20.0)

        flightModel.setInput(inputView.snapshot())
        let flight = flightModel.snapshot()
        smoothedFPS += ((1 / dt) - smoothedFPS) * 0.08

        view.clearColor = MTLClearColor(red: 0.58, green: 0.72, blue: 0.9, alpha: 1)

        if view.sampleCount > 1 {
            guard let msaaTexture else { return }
            renderPassDescriptor.colorAttachments[0].texture = msaaTexture
            renderPassDescriptor.colorAttachments[0].resolveTexture = drawable.texture
            renderPassDescriptor.colorAttachments[0].storeAction = .multisampleResolve
        } else {
            renderPassDescriptor.colorAttachments[0].texture = drawable.texture
            renderPassDescriptor.colorAttachments[0].resolveTexture = nil
            renderPassDescriptor.colorAttachments[0].storeAction = .store
        }

        guard let depthTexture else { return }
        renderPassDescriptor.depthAttachment.texture = depthTexture
        renderPassDescriptor.depthAttachment.clearDepth = 1
        renderPassDescriptor.depthAttachment.loadAction = .clear
        renderPassDescriptor.depthAttachment.storeAction = .dontCare

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor) else {
            return
        }

        encoder.setRenderPipelineState(pipelineState)
        encoder.setDepthStencilState(depthState)
        encoder.setCullMode(.none)

        let aspect = Float(view.drawableSize.width / Swift.max(view.drawableSize.height, 1))
        let projection = simd_float4x4.perspectiveRightHand(
            fovyRadians: 62 * .pi / 180,
            aspectRatio: aspect,
            nearZ: 0.5,
            farZ: 25_000
        )

        let cameraPosition = flight.position - flight.forward * 42 + flight.up * 14
        let cameraTarget = flight.position + flight.forward * 92
        let viewMatrix = simd_float4x4.lookAt(eye: cameraPosition, center: cameraTarget, up: flight.up)
        let viewProjection = projection * viewMatrix
        let sunOrbit = flight.time * 0.015
        let sunElevation = 0.34 + sin(sunOrbit * 0.19) * 0.22
        let sunDirection = simd_normalize(
            SIMD3<Float>(
                cos(sunOrbit) * 0.34,
                -Swift.max(0.14, sunElevation),
                sin(sunOrbit) * 0.24
            )
        )

        var skyMatrix = simd_float4x4.identity
        skyMatrix.columns.3 = SIMD4<Float>(cameraPosition, 1)
        var skyUniforms = Uniforms(
            viewProjectionMatrix: viewProjection,
            modelMatrix: skyMatrix,
            cameraPosition: SIMD4<Float>(cameraPosition, 1),
            sunDirection: SIMD4<Float>(sunDirection, 1),
            baseColor: SIMD4<Float>(0.56, 0.74, 0.96, 1),
            params: SIMD4<Float>(flight.time, 0, 2, 0)
        )

        encoder.setDepthStencilState(skyDepthState)
        encoder.setVertexBuffer(skyVertexBuffer, offset: 0, index: 0)
        encoder.setVertexBytes(&skyUniforms, length: MemoryLayout<Uniforms>.stride, index: 1)
        encoder.setFragmentBytes(&skyUniforms, length: MemoryLayout<Uniforms>.stride, index: 1)
        encoder.drawIndexedPrimitives(
            type: .triangle,
            indexCount: skyIndexCount,
            indexType: .uint32,
            indexBuffer: skyIndexBuffer,
            indexBufferOffset: 0
        )

        encoder.setDepthStencilState(depthState)
        let tileCenterX = round(cameraPosition.x / terrainTileSpan) * terrainTileSpan
        let tileCenterZ = round(cameraPosition.z / terrainTileSpan) * terrainTileSpan
        encoder.setVertexBuffer(terrainVertexBuffer, offset: 0, index: 0)
        for tileZ in -1 ... 1 {
            for tileX in -1 ... 1 {
                var terrainMatrix = simd_float4x4.identity
                terrainMatrix.columns.3 = SIMD4<Float>(
                    tileCenterX + Float(tileX) * terrainTileSpan,
                    0,
                    tileCenterZ + Float(tileZ) * terrainTileSpan,
                    1
                )
                var terrainUniforms = Uniforms(
                    viewProjectionMatrix: viewProjection,
                    modelMatrix: terrainMatrix,
                    cameraPosition: SIMD4<Float>(cameraPosition, 1),
                    sunDirection: SIMD4<Float>(sunDirection, 1),
                    baseColor: SIMD4<Float>(0.32, 0.46, 0.28, 1),
                    params: SIMD4<Float>(flight.time, 0.000030, 0, 0)
                )
                encoder.setVertexBytes(&terrainUniforms, length: MemoryLayout<Uniforms>.stride, index: 1)
                encoder.setFragmentBytes(&terrainUniforms, length: MemoryLayout<Uniforms>.stride, index: 1)
                encoder.drawIndexedPrimitives(
                    type: .triangle,
                    indexCount: terrainIndexCount,
                    indexType: .uint32,
                    indexBuffer: terrainIndexBuffer,
                    indexBufferOffset: 0
                )
            }
        }

        var waterMatrix = simd_float4x4.identity
        waterMatrix.columns.3.x = cameraPosition.x
        waterMatrix.columns.3.y = 0.04 + sin(flight.time * 0.13) * 0.04
        waterMatrix.columns.3.z = cameraPosition.z
        var waterUniforms = Uniforms(
            viewProjectionMatrix: viewProjection,
            modelMatrix: waterMatrix,
            cameraPosition: SIMD4<Float>(cameraPosition, 1),
            sunDirection: SIMD4<Float>(sunDirection, 1),
            baseColor: SIMD4<Float>(0.08, 0.25, 0.41, 1),
            params: SIMD4<Float>(flight.time, 0.000010, 1, 0)
        )

        encoder.setVertexBuffer(waterVertexBuffer, offset: 0, index: 0)
        encoder.setVertexBytes(&waterUniforms, length: MemoryLayout<Uniforms>.stride, index: 1)
        encoder.setFragmentBytes(&waterUniforms, length: MemoryLayout<Uniforms>.stride, index: 1)
        encoder.drawIndexedPrimitives(
            type: .triangle,
            indexCount: waterIndexCount,
            indexType: .uint32,
            indexBuffer: waterIndexBuffer,
            indexBufferOffset: 0
        )

        encoder.endEncoding()
        commandBuffer.present(drawable)
        commandBuffer.commit()

        if now - lastHUDSampleTime > 0.1 {
            lastHUDSampleTime = now
            var hudText = String(
                format: "FPS %.0f | SPD %.0f | ALT %.0f | W/S pitch  A/D roll-turn  Q/E throttle",
                smoothedFPS,
                flight.speed,
                Swift.max(flight.position.y, 0)
            )
            if flight.stallFactor > 0.62 {
                hudText += " | STALL"
            }
            DispatchQueue.main.async { [weak self] in
                self?.hudUpdate?(hudText)
            }
        }
    }

    private func resizeAttachments(
        drawableSize: CGSize,
        sampleCount: Int,
        colorPixelFormat: MTLPixelFormat
    ) {
        let width = Swift.max(Int(drawableSize.width.rounded(.up)), 1)
        let height = Swift.max(Int(drawableSize.height.rounded(.up)), 1)

        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        depthDescriptor.usage = [.renderTarget]
        depthDescriptor.storageMode = .private
        depthDescriptor.sampleCount = sampleCount
        if sampleCount > 1 {
            depthDescriptor.textureType = .type2DMultisample
        }
        depthTexture = device.makeTexture(descriptor: depthDescriptor)

        guard sampleCount > 1 else {
            msaaTexture = nil
            return
        }

        let msaaDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: colorPixelFormat,
            width: width,
            height: height,
            mipmapped: false
        )
        msaaDescriptor.textureType = .type2DMultisample
        msaaDescriptor.usage = [.renderTarget]
        msaaDescriptor.storageMode = .private
        msaaDescriptor.sampleCount = sampleCount
        msaaTexture = device.makeTexture(descriptor: msaaDescriptor)
    }

    private static func buildPipeline(
        device: MTLDevice,
        colorPixelFormat: MTLPixelFormat,
        depthPixelFormat: MTLPixelFormat,
        sampleCount: Int
    ) -> (pipeline: MTLRenderPipelineState, depth: MTLDepthStencilState, skyDepth: MTLDepthStencilState)? {
        guard
            let library = try? device.makeLibrary(source: shaderSource, options: nil),
            let vertexFunction = library.makeFunction(name: "vertex_main"),
            let fragmentFunction = library.makeFunction(name: "fragment_main")
        else {
            return nil
        }

        let vertexDescriptor = MTLVertexDescriptor()
        vertexDescriptor.attributes[0].bufferIndex = 0
        vertexDescriptor.attributes[0].format = .float3
        vertexDescriptor.attributes[0].offset = 0
        vertexDescriptor.attributes[1].bufferIndex = 0
        vertexDescriptor.attributes[1].format = .float3
        vertexDescriptor.attributes[1].offset = MemoryLayout<SIMD3<Float>>.stride
        vertexDescriptor.layouts[0].stride = MemoryLayout<Vertex>.stride

        let pipelineDescriptor = MTLRenderPipelineDescriptor()
        pipelineDescriptor.vertexFunction = vertexFunction
        pipelineDescriptor.fragmentFunction = fragmentFunction
        pipelineDescriptor.vertexDescriptor = vertexDescriptor
        pipelineDescriptor.colorAttachments[0].pixelFormat = colorPixelFormat
        pipelineDescriptor.depthAttachmentPixelFormat = depthPixelFormat
        pipelineDescriptor.rasterSampleCount = sampleCount

        let depthDescriptor = MTLDepthStencilDescriptor()
        depthDescriptor.depthCompareFunction = .less
        depthDescriptor.isDepthWriteEnabled = true

        let skyDepthDescriptor = MTLDepthStencilDescriptor()
        skyDepthDescriptor.depthCompareFunction = .always
        skyDepthDescriptor.isDepthWriteEnabled = false

        guard
            let depthState = device.makeDepthStencilState(descriptor: depthDescriptor),
            let skyDepthState = device.makeDepthStencilState(descriptor: skyDepthDescriptor),
            let pipelineState = try? device.makeRenderPipelineState(descriptor: pipelineDescriptor)
        else {
            return nil
        }
        return (pipelineState, depthState, skyDepthState)
    }

    private static func preferredSampleCount(for device: MTLDevice) -> Int {
        if device.supportsTextureSampleCount(8) { return 8 }
        if device.supportsTextureSampleCount(4) { return 4 }
        if device.supportsTextureSampleCount(2) { return 2 }
        return 1
    }

    private static func makeTerrainMesh(gridSize: Int, spacing: Float) -> Mesh {
        let halfExtent = Float(gridSize - 1) * spacing * 0.5

        var vertices = [Vertex]()
        vertices.reserveCapacity(gridSize * gridSize)

        for z in 0 ..< gridSize {
            for x in 0 ..< gridSize {
                let worldX = Float(x) * spacing - halfExtent
                let worldZ = Float(z) * spacing - halfExtent
                let worldY = terrainHeight(x: worldX, z: worldZ)
                let normalSample = spacing * 0.8
                let hL = terrainHeight(x: worldX - normalSample, z: worldZ)
                let hR = terrainHeight(x: worldX + normalSample, z: worldZ)
                let hD = terrainHeight(x: worldX, z: worldZ - normalSample)
                let hU = terrainHeight(x: worldX, z: worldZ + normalSample)
                let normal = simd_normalize(SIMD3<Float>(hL - hR, 2 * normalSample, hD - hU))
                vertices.append(Vertex(position: SIMD3<Float>(worldX, worldY, worldZ), normal: normal))
            }
        }

        var indices = [UInt32]()
        indices.reserveCapacity((gridSize - 1) * (gridSize - 1) * 6)
        for z in 0 ..< (gridSize - 1) {
            for x in 0 ..< (gridSize - 1) {
                let i0 = UInt32(z * gridSize + x)
                let i1 = i0 + 1
                let i2 = i0 + UInt32(gridSize)
                let i3 = i2 + 1
                indices.append(contentsOf: [i0, i2, i1, i1, i2, i3])
            }
        }

        return Mesh(vertices: vertices, indices: indices)
    }

    private static func makeWaterMesh(size: Float) -> Mesh {
        let y: Float = 0
        let n = SIMD3<Float>(0, 1, 0)
        let vertices = [
            Vertex(position: SIMD3<Float>(-size, y, -size), normal: n),
            Vertex(position: SIMD3<Float>(size, y, -size), normal: n),
            Vertex(position: SIMD3<Float>(size, y, size), normal: n),
            Vertex(position: SIMD3<Float>(-size, y, size), normal: n),
        ]
        let indices: [UInt32] = [0, 1, 2, 0, 2, 3]
        return Mesh(vertices: vertices, indices: indices)
    }

    private static func makeSkyMesh(radius: Float, segments: Int, rings: Int) -> Mesh {
        var vertices = [Vertex]()
        vertices.reserveCapacity((segments + 1) * (rings + 1))

        for ring in 0 ... rings {
            let v = Float(ring) / Float(rings)
            let theta = v * .pi
            let y = cos(theta)
            let circleRadius = sin(theta)

            for segment in 0 ... segments {
                let u = Float(segment) / Float(segments)
                let phi = u * 2 * .pi
                let x = cos(phi) * circleRadius
                let z = sin(phi) * circleRadius
                let normal = SIMD3<Float>(x, y, z)
                vertices.append(Vertex(position: normal * radius, normal: normal))
            }
        }

        var indices = [UInt32]()
        indices.reserveCapacity(rings * segments * 6)
        let row = segments + 1
        for ring in 0 ..< rings {
            for segment in 0 ..< segments {
                let i0 = UInt32(ring * row + segment)
                let i1 = i0 + 1
                let i2 = i0 + UInt32(row)
                let i3 = i2 + 1
                indices.append(contentsOf: [i0, i2, i1, i1, i2, i3])
            }
        }
        return Mesh(vertices: vertices, indices: indices)
    }

    private static func terrainHeight(x: Float, z: Float) -> Float {
        // Continental base with multiple island masses
        let c0 = sin(x * 0.00065) * 180 + cos(z * 0.00058) * 160
        let c1 = sin((x + z) * 0.00035) * 110 + cos((x - z) * 0.00032) * 95
        // Mountain ridges with sharp folds
        let ridge0 = abs(sin((x * 0.83 + z * 0.56) * 0.0028)) * 65
        let ridge1 = abs(sin((x * 0.42 - z * 0.91) * 0.0035)) * 48
        // Medium rocky hills
        let hills = sin(x * 0.0085) * 18 + cos(z * 0.0075) * 15
                   + sin((x + z) * 0.012) * 9 + cos((x - z) * 0.014) * 7
        // Fine detail bumps
        let detail = sin(x * 0.032) * 4.5 + cos(z * 0.028) * 3.8
                    + sin((x * 1.3 + z * 0.7) * 0.045) * 2.2
        // Coastal cliffs: sharp elevation change near sea level
        let raw = c0 + c1 + ridge0 + ridge1 + hills + detail - 160
        // Sharpen the coastline transition
        if raw > -8 && raw < 25 {
            let coastal = (raw + 8) / 33.0 // 0 to 1 through coastal zone
            let steepened = coastal * coastal * coastal // cubic steepening
            return -8 + steepened * 33.0
        }
        return raw
    }

    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct VertexIn {
        float3 position [[attribute(0)]];
        float3 normal [[attribute(1)]];
    };

    struct Uniforms {
        float4x4 viewProjectionMatrix;
        float4x4 modelMatrix;
        float4 cameraPosition;
        float4 sunDirection;
        float4 baseColor;
        float4 params;
    };

    struct VertexOut {
        float4 position [[position]];
        float3 worldPos;
        float3 normal;
    };

    vertex VertexOut vertex_main(VertexIn in [[stage_in]], constant Uniforms& uniforms [[buffer(1)]]) {
        VertexOut out;
        float4 worldPos = uniforms.modelMatrix * float4(in.position, 1.0);
        out.position = uniforms.viewProjectionMatrix * worldPos;
        out.worldPos = worldPos.xyz;
        out.normal = normalize((uniforms.modelMatrix * float4(in.normal, 0.0)).xyz);
        return out;
    }

    inline float detailNoise(float2 p) {
        float n = sin(p.x) * cos(p.y);
        n += 0.5 * sin(p.x * 2.13 + 1.2) * cos(p.y * 1.73 - 0.6);
        n += 0.25 * sin(p.x * 4.31 - 1.1) * cos(p.y * 3.97 + 0.9);
        return n;
    }

    inline float hash12(float2 p) {
        float3 p3 = fract(float3(p.xyx) * 0.1031);
        p3 += dot(p3, p3.yzx + 33.33);
        return fract((p3.x + p3.y) * p3.z);
    }

    inline float noise2(float2 p) {
        float2 i = floor(p);
        float2 f = fract(p);

        float a = hash12(i);
        float b = hash12(i + float2(1.0, 0.0));
        float c = hash12(i + float2(0.0, 1.0));
        float d = hash12(i + float2(1.0, 1.0));

        float2 u = f * f * (3.0 - 2.0 * f);
        return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
    }

    inline float fbm(float2 p) {
        float value = 0.0;
        float amplitude = 0.5;
        for (int i = 0; i < 4; ++i) {
            value += amplitude * noise2(p);
            p = p * 2.03 + float2(17.2, 9.1);
            amplitude *= 0.5;
        }
        return value;
    }

    // ACES filmic tonemapping (high contrast, saturated)
    inline float3 ACESFilm(float3 x) {
        float a = 2.51;
        float b = 0.03;
        float c = 2.43;
        float d = 0.59;
        float e = 0.14;
        return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
    }

    // Compute sky color for a given ray direction (reused by sky dome and water reflection)
    inline float3 computeSky(float3 rayDir, float3 sunDir, float time) {
        float elevation = clamp(rayDir.y, -0.1, 1.0);
        // Rich blue zenith, slightly warm pale horizon (like MSFS)
        float3 zenith = float3(0.06, 0.24, 0.68);
        float3 horizon = float3(0.55, 0.72, 0.88);
        float3 nadir = float3(0.10, 0.18, 0.32);
        float3 skyColor;
        if (elevation >= 0.0) {
            float t = pow(elevation, 0.38);
            skyColor = mix(horizon, zenith, t);
        } else {
            skyColor = mix(horizon, nadir, pow(-elevation, 0.6));
        }

        // Sun glow + disc
        float sunDot = max(dot(rayDir, sunDir), 0.0);
        float sunHalo = exp2(-22.0 * (1.0 - sunDot));
        float sunDisc = smoothstep(0.9995, 0.99998, sunDot);
        skyColor += float3(1.0, 0.93, 0.74) * (sunHalo * 1.1 + sunDisc * 14.0);

        // Warm horizon glow near sun azimuth
        float sunHorizonGlow = pow(sunDot, 6.0) * exp(-max(elevation, 0.0) * 4.0);
        skyColor += float3(0.50, 0.32, 0.12) * sunHorizonGlow * 0.40;

        // Clouds: multi-layer with domain warping for organic shapes
        if (elevation > 0.005) {
            float cloudElev = max(elevation + 0.10, 0.08);
            float2 cloudUV = rayDir.xz / cloudElev;
            // Domain warp for organic cloud edges
            float2 cwarp = float2(
                fbm(cloudUV * 0.4 + float2(time * 0.005, 0.0)),
                fbm(cloudUV * 0.4 + float2(0.0, time * 0.004))
            ) * 1.6;
            float2 warpedCUV = cloudUV + cwarp;

            // High cumulus layer
            float c0 = fbm(warpedCUV * 0.45 + float2(time * 0.006, -time * 0.002));
            float c1 = fbm(warpedCUV * 1.10 + float2(-time * 0.009, time * 0.003));
            float c2 = fbm(warpedCUV * 2.40 + float2(time * 0.015, -time * 0.008));
            float density = c0 * 0.50 + c1 * 0.32 + c2 * 0.18;
            // Sculpt holes for more natural coverage
            float holes = fbm(warpedCUV * 0.7 + float2(-time * 0.004, time * 0.006));
            density -= holes * 0.20;
            float mask = smoothstep(0.30, 0.56, density) * smoothstep(0.005, 0.35, elevation);

            // Lower thin cirrus layer
            float2 cirrusUV = cloudUV * 0.22 + float2(time * 0.012, -time * 0.005);
            float cirrus = fbm(cirrusUV) * 0.55 + fbm(cirrusUV * 2.3 + float2(1.7, -0.8)) * 0.45;
            float cirrusMask = smoothstep(0.44, 0.70, cirrus) * smoothstep(0.12, 0.50, elevation) * 0.32;

            // Cloud lighting with self-shadowing
            float cloudSunLight = 0.35 + pow(sunDot, 2.5) * 0.65;
            float selfShadow = 0.7 + smoothstep(0.42, 0.68, density) * 0.3;
            cloudSunLight *= selfShadow;
            float3 cloudDark = float3(0.44, 0.49, 0.57);
            float3 cloudBright = float3(0.97, 0.96, 0.93);
            float3 cc = mix(cloudDark, cloudBright, cloudSunLight);
            // Silver lining on edges
            float edgeFactor = smoothstep(0.30, 0.40, density) * (1.0 - smoothstep(0.40, 0.56, density));
            cc += float3(0.10, 0.06, 0.01) * edgeFactor * cloudSunLight;

            // Cirrus tint (wispy, bright)
            float3 cirrusColor = mix(float3(0.74, 0.79, 0.87), float3(0.95, 0.94, 0.90), cloudSunLight);

            skyColor = mix(skyColor, cc, mask * 0.90);
            skyColor = mix(skyColor, cirrusColor, cirrusMask);
        }

        // Very subtle atmospheric haze band at horizon
        float haze = exp(-max(elevation, 0.0) * 6.0);
        skyColor = mix(skyColor, float3(0.70, 0.78, 0.88), haze * 0.12);
        return skyColor;
    }

    fragment float4 fragment_main(VertexOut in [[stage_in]], constant Uniforms& uniforms [[buffer(1)]]) {
        float material = uniforms.params.z;
        float time = uniforms.params.x;
        float fogDensity = uniforms.params.y;

        float3 normal = normalize(in.normal);
        float3 sunDir = normalize(-uniforms.sunDirection.xyz);
        float3 viewDir = normalize(uniforms.cameraPosition.xyz - in.worldPos);

        // === SKY DOME ===
        if (material > 1.5) {
            float3 rayDir = normalize(in.worldPos - uniforms.cameraPosition.xyz);
            float3 skyColor = computeSky(rayDir, sunDir, time);
            return float4(ACESFilm(skyColor * 1.15), 1.0);
        }

        float distToCamera = distance(uniforms.cameraPosition.xyz, in.worldPos);

        // === TERRAIN ===
        float3 baseColor;
        if (material < 0.5) {
            float elevation = in.worldPos.y;
            float slope = clamp(1.0 - normal.y, 0.0, 1.0);
            float2 wp = in.worldPos.xz;

            // Noise octaves for biome and texture
            float moisture = fbm(wp * 0.0012 + float2(4.2, -1.7));
            float rockiness = fbm(wp * 0.0038 + float2(-2.1, 6.8));
            float vegetation = fbm(wp * 0.0065 + float2(1.4, 3.2));
            float urbanNoise = noise2(wp * 0.0045 + float2(0.5, 2.8));
            float patchNoise = noise2(wp * 0.012 + float2(-3.1, 1.4));

            // Perturb elevation with noise to break biome banding
            float elevNoise = fbm(wp * 0.0018 + float2(7.3, -3.1)) * 55.0 - 27.0;
            float elevP = elevation + elevNoise;

            float lowland = smoothstep(-15.0, 55.0, elevP);
            float highland = smoothstep(85.0, 220.0, elevP);
            float alpine = smoothstep(210.0, 340.0, elevP);
            float beach = smoothstep(-6.0, 1.0, elevation) * (1.0 - smoothstep(1.0, 14.0, elevation));
            float coastal = smoothstep(1.0, 45.0, elevP) * (1.0 - smoothstep(45.0, 100.0, elevP));

            // DARK, saturated biome palette (like satellite imagery)
            float3 deepForest  = float3(0.015, 0.05, 0.02);
            float3 forest      = float3(0.025, 0.08, 0.035);
            float3 grassGreen  = float3(0.06, 0.14, 0.05);
            float3 pasture     = float3(0.10, 0.18, 0.06);
            float3 dryGrass    = float3(0.16, 0.15, 0.08);
            float3 scrub       = float3(0.14, 0.12, 0.07);
            float3 farmland    = float3(0.11, 0.10, 0.05);
            float3 urban       = float3(0.16, 0.15, 0.14);
            float3 urbanDark   = float3(0.10, 0.09, 0.08);
            float3 dirtRoad    = float3(0.18, 0.15, 0.11);
            float3 rockLight   = float3(0.20, 0.18, 0.16);
            float3 rockDark    = float3(0.12, 0.11, 0.10);
            float3 cliff       = float3(0.22, 0.20, 0.17);
            float3 beachSand   = float3(0.38, 0.34, 0.26);
            float3 snow        = float3(0.82, 0.84, 0.86);

            // Start with forest base
            baseColor = mix(deepForest, forest, clamp(vegetation + 0.2, 0.0, 1.0));

            // Lowland: varied greens
            float greenType = patchNoise;
            float3 lowlandColor = mix(grassGreen, pasture, smoothstep(0.35, 0.65, greenType));
            lowlandColor = mix(lowlandColor, dryGrass, smoothstep(0.55, 0.80, moisture));
            baseColor = mix(baseColor, lowlandColor, lowland * (1.0 - highland));

            // Farmland patches (rectangular-ish patterns in lowlands)
            float farmGrid = sin(wp.x * 0.0085) * sin(wp.y * 0.0092);
            float farmMask = smoothstep(0.3, 0.7, farmGrid) * coastal * (1.0 - slope * 3.0);
            float3 farmColor = mix(farmland, pasture, patchNoise);
            baseColor = mix(baseColor, farmColor, farmMask * 0.55);

            // Scrubland in dry zones
            baseColor = mix(baseColor, scrub, smoothstep(0.42, 0.80, moisture) * lowland * 0.5);

            // Urban/settlement zones (concentrated in coastal lowlands)
            float settleDensity = noise2(wp * 0.009) * noise2(wp * 0.024 + float2(7.7, 3.3));
            float gridPattern = abs(sin(wp.x * 0.042)) * abs(sin(wp.y * 0.038));
            float settleMask = smoothstep(0.15, 0.35, settleDensity) * coastal * (1.0 - slope * 4.0);
            float3 settleColor = mix(urbanDark, urban, gridPattern);
            baseColor = mix(baseColor, settleColor, clamp(settleMask, 0.0, 0.6));

            // Roads (thin line network in settled areas)
            float road0 = smoothstep(0.97, 1.0, sin(wp.x * 0.018 + wp.y * 0.005));
            float road1 = smoothstep(0.97, 1.0, sin(wp.y * 0.016 - wp.x * 0.003));
            float roadMask = max(road0, road1) * (1.0 - highland) * (1.0 - slope * 5.0);
            baseColor = mix(baseColor, dirtRoad, roadMask * 0.7);

            // Beach
            baseColor = mix(baseColor, beachSand, beach);

            // Cliff faces
            float cliffMask = smoothstep(0.28, 0.65, slope);
            float3 cliffColor = mix(rockDark, cliff, rockiness);
            baseColor = mix(baseColor, cliffColor, cliffMask * 0.88);

            // Highland rock transition
            baseColor = mix(baseColor, rockLight, highland * 0.45);
            baseColor = mix(baseColor, rockDark, alpine * 0.5);

            // Snow caps (only on highest peaks with noise variation)
            float snowNoise = fbm(wp * 0.005 + float2(2.2, -4.1)) * 45.0;
            float snowLine = 310.0 + snowNoise - slope * 130.0;
            baseColor = mix(baseColor, snow, smoothstep(snowLine, snowLine + 65.0, elevation));

            // Multi-scale surface texture with organic color variation
            float macro = detailNoise(wp * 0.015);
            float meso = detailNoise(wp * 0.055);
            float micro = detailNoise(wp * 0.20);
            float distFade = clamp(exp(-distToCamera * 0.00005), 0.0, 1.0);
            baseColor *= 0.87 + macro * 0.08 + meso * 0.05 * distFade + micro * 0.025 * distFade;
            // Organic hue shift: green-brown variation
            float hueShift = fbm(wp * 0.003 + float2(-5.5, 2.7)) * 0.04 - 0.02;
            baseColor.r += hueShift * 0.5;
            baseColor.g -= hueShift * 0.25;

            // Normal perturbation for extra relief detail
            normal = normalize(normal + float3(
                meso * 0.06 + micro * 0.04 * distFade, 0.0,
                macro * 0.07 + micro * 0.03 * distFade
            ));

            // --- Lighting: strong contrast between sun/shadow ---
            float ndl = max(dot(normal, sunDir), 0.0);
            // Wrap lighting for softer shadow transition
            float wrap = max((dot(normal, sunDir) + 0.15) / 1.15, 0.0);
            float skyAmbient = 0.08 + 0.04 * clamp(normal.y, 0.0, 1.0);
            // Bounce light from below (ground scattered)
            float bounce = clamp(-normal.y * 0.5 + 0.5, 0.0, 1.0) * 0.03;
            float3 ambientColor = baseColor * (skyAmbient + bounce);
            float3 directColor = baseColor * wrap * 0.82;
            float3 lit = ambientColor + directColor;

            // Specular highlight on wet/rocky surfaces
            float3 halfVec = normalize(viewDir + sunDir);
            float terrainSpec = pow(max(dot(normal, halfVec), 0.0), 32.0) * 0.04 * clamp(slope + rockiness * 0.3, 0.0, 1.0);
            lit += float3(1.0, 0.95, 0.85) * terrainSpec * ndl;

            // Rim light on edges
            float rim = pow(1.0 - max(dot(viewDir, normal), 0.0), 4.0);
            lit += float3(0.04, 0.05, 0.08) * rim * ndl;

            // Atmospheric perspective: sky-matched haze for seamless horizon
            float atmFog = 1.0 - exp(-distToCamera * fogDensity);
            atmFog = clamp(atmFog, 0.0, 0.72);
            float3 viewRay = normalize(in.worldPos - uniforms.cameraPosition.xyz);
            float3 atmColor = computeSky(float3(viewRay.x, max(viewRay.y, 0.02), viewRay.z), sunDir, time) * 0.72;
            float3 color = mix(lit, atmColor, atmFog * atmFog);
            return float4(ACESFilm(color * 1.25), 1.0);
        }

        // === OCEAN ===
        float2 origUV = in.worldPos.xz;
        // Domain warping to break pattern repetition
        float2 warp = float2(
            fbm(origUV * 0.00018 + float2(3.7, -2.1)),
            fbm(origUV * 0.00015 + float2(-1.3, 5.4))
        ) * 700.0;
        float2 worldUV = origUV + warp;
        // Detail fades with distance (smooth ocean at horizon)
        float detailFade = clamp(exp(-distToCamera * 0.00012), 0.0, 1.0);

        // --- Multi-directional wave normals with VISIBLE motion ---
        float3 waveN = float3(0.0, 1.0, 0.0);

        // Large ocean swells (visible rolling motion)
        float p0 = dot(worldUV, float2(0.70, 0.71)) * 0.0055 + time * 0.80;
        float p1 = dot(worldUV, float2(-0.50, 0.87)) * 0.0072 + time * 0.65;
        waveN.xz += float2(cos(p0) * 0.70, cos(p0) * 0.71) * 0.022;
        waveN.xz += float2(-cos(p1) * 0.50, cos(p1) * 0.87) * 0.018;

        // Medium wind waves (clear movement)
        float p2 = dot(worldUV, float2(0.87, -0.50)) * 0.018 + time * 1.4;
        float p3 = dot(worldUV, float2(-0.42, -0.91)) * 0.024 + time * 1.15;
        float p4 = dot(worldUV, float2(0.30, 0.95)) * 0.032 + time * 1.65;
        waveN.xz += float2(cos(p2) * 0.87, -cos(p2) * 0.50) * 0.015 * detailFade;
        waveN.xz += float2(-cos(p3) * 0.42, -cos(p3) * 0.91) * 0.012 * detailFade;
        waveN.xz += float2(cos(p4) * 0.30, cos(p4) * 0.95) * 0.010 * detailFade;

        // Small choppy waves (fast, close-up only)
        float p5 = dot(worldUV, float2(0.62, 0.78)) * 0.065 + time * 2.8;
        float p6 = dot(worldUV, float2(-0.81, 0.59)) * 0.088 + time * 2.3;
        float rippleFade = detailFade * detailFade;
        waveN.xz += float2(cos(p5) * 0.62, cos(p5) * 0.78) * 0.007 * rippleFade;
        waveN.xz += float2(-cos(p6) * 0.81, cos(p6) * 0.59) * 0.006 * rippleFade;

        // Fine noise ripples (animated)
        float ripple = noise2(worldUV * 0.04 + float2(time * 0.55, -time * 0.38)) * 2.0 - 1.0;
        float ripple2 = noise2(worldUV * 0.09 + float2(-time * 0.32, time * 0.28)) * 2.0 - 1.0;
        waveN.xz += float2(ripple * 0.006, ripple2 * 0.006) * rippleFade;
        normal = normalize(waveN);

        // --- Ocean base color with depth-based tinting ---
        float3 oceanDeep = float3(0.010, 0.035, 0.10);
        float3 oceanMid  = float3(0.02, 0.07, 0.18);
        float3 oceanSurf = float3(0.04, 0.12, 0.26);
        float3 shallowTurq = float3(0.04, 0.20, 0.24);

        // Wave-driven color variation (trough=dark, crest=lighter)
        float waveTone = clamp(sin(p0) * 0.3 + sin(p1) * 0.2 + sin(p2) * 0.1 + 0.5, 0.0, 1.0);
        baseColor = mix(oceanDeep, oceanMid, waveTone);
        baseColor = mix(baseColor, oceanSurf, waveTone * waveTone * 0.5);

        // Shallow water: turquoise near coastlines using continental shelf depth
        float2 oceanPos = origUV;
        float continent = sin(oceanPos.x * 0.00065) * 180.0 + cos(oceanPos.y * 0.00058) * 160.0
                        + sin((oceanPos.x + oceanPos.y) * 0.00035) * 110.0
                        + cos((oceanPos.x - oceanPos.y) * 0.00032) * 95.0 - 160.0;
        float shelfDepth = clamp(-continent, 0.0, 200.0);
        float shallowFactor = 1.0 - clamp(shelfDepth * 0.022, 0.0, 1.0);
        baseColor = mix(baseColor, shallowTurq, shallowFactor * 0.55);

        // --- Subsurface scattering (subtle teal tint when sun-facing) ---
        float3 sssColor = float3(0.01, 0.14, 0.12);
        float viewSunDot = max(dot(-viewDir, sunDir), 0.0);
        float sss = pow(viewSunDot, 4.0) * 0.25 + pow(max(dot(normal, sunDir), 0.0), 2.5) * 0.15;
        baseColor += sssColor * sss * detailFade;

        // --- Fresnel reflection (Schlick, physically based) ---
        float NdotV = max(dot(viewDir, normal), 0.0);
        float F0 = 0.02;
        float fresnel = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);
        fresnel = clamp(fresnel, 0.02, 0.55);

        // Reflected sky (actual sky lookup, slightly tinted)
        float3 reflDir = reflect(-viewDir, normal);
        reflDir.y = max(reflDir.y, 0.01);
        float3 reflSky = computeSky(reflDir, sunDir, time) * 0.62;
        baseColor = mix(baseColor, reflSky, fresnel);

        // --- Diffuse lighting (darker overall) ---
        float ndl = max(dot(normal, sunDir), 0.0);
        float3 lit = baseColor * (0.10 + ndl * 0.38);

        // --- Sun reflection path (the golden streak like MSFS) ---
        float3 halfVec = normalize(viewDir + sunDir);
        float NdotH = max(dot(normal, halfVec), 0.0);

        // Very wide soft sun glow on water (the broad golden sheen)
        float specUltraWide = pow(NdotH, 8.0) * 0.18;
        // Medium sun path
        float specWide = pow(NdotH, 48.0) * 0.50;
        // Focused bright center
        float specMid = pow(NdotH, 300.0) * 2.0;
        // Sharp sun disc reflection
        float specTight = pow(NdotH, 2000.0) * 8.0;

        // Fine glitter sparkles in sun path (animated with time)
        float glitterN1 = noise2(worldUV * 0.035 + float2(time * 1.4, -time * 0.9));
        float glitterN2 = noise2(worldUV * 0.08 + float2(-time * 0.8, time * 0.7));
        float glitterMask = smoothstep(0.50, 0.92, glitterN1) * smoothstep(0.45, 0.88, glitterN2);
        // Glitter only in sun reflection direction
        float3 reflVec = reflect(-sunDir, normal);
        float sunReflDot = max(dot(reflVec, viewDir), 0.0);
        float glitter = pow(sunReflDot, 200.0) * glitterMask * 3.5 * rippleFade;

        // Sun path stripe (wider along sun-to-view line on xz plane)
        float2 vXZ = normalize(viewDir.xz + float2(0.0001, 0.0));
        float2 sXZ = normalize(sunDir.xz + float2(0.0001, 0.0));
        float sunStripe = pow(max(dot(vXZ, sXZ), 0.0), 3.0);

        // Combine: warm golden tone for all sun reflection
        float totalSpec = (specUltraWide + specWide + specMid + specTight) * (0.5 + sunStripe * 0.7)
                          + glitter;
        float3 sunColor = float3(1.0, 0.94, 0.80);
        lit += sunColor * totalSpec;

        // Whitecap foam on wave crests
        float crestHeight = sin(p0) * 0.45 + sin(p2) * 0.35 + sin(p5) * 0.20;
        float foamMask = smoothstep(0.52, 0.82, crestHeight) * detailFade;
        float foamDetail = noise2(worldUV * 0.14 + float2(time * 1.1, -time * 0.7));
        foamMask *= smoothstep(0.28, 0.68, foamDetail);
        lit = mix(lit, float3(0.62, 0.70, 0.76), foamMask * 0.30);

        // --- Distance haze (sky-matched for seamless horizon) ---
        float distFactor = 1.0 - exp(-distToCamera * fogDensity);
        distFactor = clamp(distFactor * 0.25, 0.0, 0.35);
        float3 viewRay = normalize(in.worldPos - uniforms.cameraPosition.xyz);
        float3 hazeColor = computeSky(float3(viewRay.x, max(viewRay.y, 0.01), viewRay.z), sunDir, time) * 0.62;
        float3 color = mix(lit, hazeColor, distFactor);

        return float4(ACESFilm(color * 1.4), 1.0);
    }
    """
}

private final class AppDelegate: NSObject, NSApplicationDelegate {
    private var window: NSWindow?
    private var renderer: Renderer?
    private let hudLabel = NSTextField(labelWithString: "Initializing Metal flight sim...")

    func applicationDidFinishLaunching(_ notification: Notification) {
        guard let device = MTLCreateSystemDefaultDevice() else {
            NSApp.terminate(nil)
            return
        }

        NSApp.mainMenu = makeMainMenu()

        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1600, height: 900),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "FlightSim • Apple Silicon Metal"
        window.center()

        let rootView = NSView(frame: window.contentView?.bounds ?? .zero)
        rootView.wantsLayer = true

        let metalView = FlightInputView(frame: .zero, device: device)
        metalView.translatesAutoresizingMaskIntoConstraints = false
        rootView.addSubview(metalView)
        NSLayoutConstraint.activate([
            metalView.leadingAnchor.constraint(equalTo: rootView.leadingAnchor),
            metalView.trailingAnchor.constraint(equalTo: rootView.trailingAnchor),
            metalView.topAnchor.constraint(equalTo: rootView.topAnchor),
            metalView.bottomAnchor.constraint(equalTo: rootView.bottomAnchor),
        ])

        configureHUD(in: rootView)
        window.contentView = rootView
        window.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(metalView)

        guard let renderer = Renderer(view: metalView) else {
            NSApp.terminate(nil)
            return
        }
        renderer.hudUpdate = { [weak self] text in
            self?.hudLabel.stringValue = text
        }

        self.window = window
        self.renderer = renderer
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    private func configureHUD(in rootView: NSView) {
        hudLabel.translatesAutoresizingMaskIntoConstraints = false
        hudLabel.isEditable = false
        hudLabel.isSelectable = false
        hudLabel.isBordered = false
        hudLabel.drawsBackground = true
        hudLabel.backgroundColor = NSColor(calibratedWhite: 0, alpha: 0.34)
        hudLabel.textColor = NSColor(calibratedWhite: 0.97, alpha: 1)
        hudLabel.font = NSFont.monospacedSystemFont(ofSize: 13, weight: .semibold)

        rootView.addSubview(hudLabel)
        NSLayoutConstraint.activate([
            hudLabel.leadingAnchor.constraint(equalTo: rootView.leadingAnchor, constant: 14),
            hudLabel.topAnchor.constraint(equalTo: rootView.topAnchor, constant: 10),
            hudLabel.widthAnchor.constraint(equalToConstant: 840),
        ])
    }

    private func makeMainMenu() -> NSMenu {
        let mainMenu = NSMenu()
        let appItem = NSMenuItem()
        mainMenu.addItem(appItem)

        let appMenu = NSMenu()
        appItem.submenu = appMenu
        appMenu.addItem(
            withTitle: "Quit FlightSim",
            action: #selector(NSApplication.terminate(_:)),
            keyEquivalent: "q"
        )
        return mainMenu
    }
}

@main
struct FlightSimApp {
    static func main() {
        let app = NSApplication.shared
        let delegate = AppDelegate()
        app.delegate = delegate
        app.setActivationPolicy(.regular)
        app.run()
    }
}
