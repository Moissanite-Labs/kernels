import Darwin
import Foundation
import Metal

// Inputs are generated privately by the supplied fixture builder. Keep all
// expert rows in one allocation per plane. Only the route indices change.
struct Bench {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let library: MTLLibrary
    let repeats: Int

    init(_ path: String, _ count: Int) throws {
        guard let dev = MTLCreateSystemDefaultDevice(), dev.hasUnifiedMemory,
              let q = dev.makeCommandQueue(), count > 0 else {
            fatalError("Need unified memory, a command queue and positive repeats")
        }
        device = dev
        queue = q
        library = try dev.makeLibrary(URL: URL(fileURLWithPath: path))
        repeats = count
        print("swift device=\(dev.name) repeats=\(count)")
    }

    func allocate(_ bytes: Int) -> MTLBuffer {
        guard let b = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            fatalError("Shared buffer allocation failed")
        }
        memset(b.contents(), 0xff, bytes)
        return b
    }

    func plane(_ dir: URL, _ name: String, _ bytes: Int) -> MTLBuffer {
        let fd = Darwin.open(dir.appendingPathComponent(name).path, O_RDONLY)
        guard fd >= 0 else { fatalError("Missing plane \(name)") }
        defer { Darwin.close(fd) }
        var info = stat()
        guard fstat(fd, &info) == 0, info.st_size == Int64(bytes) else {
            fatalError("Wrong length for plane \(name)")
        }
        let buffer = allocate(bytes)
        // Read directly into the allocation used by the device.
        var pos = 0
        while pos < bytes {
            let n = Darwin.read(fd, buffer.contents().advanced(by: pos), bytes - pos)
            if n < 0 && errno == EINTR { continue }
            guard n > 0 else { fatalError("Short read for \(name)") }
            pos += n
        }
        return buffer
    }

    func run(_ name: String, _ buffers: [MTLBuffer], _ groups: MTLSize) throws -> Double {
        guard let fn = library.makeFunction(name: name) else { fatalError("Missing \(name)") }
        let pipeline = try device.makeComputePipelineState(function: fn)
        precondition(pipeline.threadExecutionWidth == 32 && pipeline.maxTotalThreadsPerThreadgroup >= 32)
        let shape = MTLSize(width: 32, height: 1, depth: 1)
        func dispatch(_ count: Int) -> Double {
            guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
                fatalError("Cannot create command buffer")
            }
            enc.setComputePipelineState(pipeline)
            for (i, buffer) in buffers.enumerated() {
                enc.setBuffer(buffer, offset: 0, index: i)
            }
            for _ in 0..<count {
                enc.dispatchThreadgroups(groups, threadsPerThreadgroup: shape)
            }
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            guard cb.status == .completed else {
                fatalError(cb.error?.localizedDescription ?? "Device execution failed")
            }
            let elapsed = cb.gpuEndTime - cb.gpuStartTime
            precondition(elapsed.isFinite && elapsed > 0)
            return elapsed * 1e6 / Double(count)
        }
        _ = dispatch(3)
        return (0..<7).map { _ in dispatch(repeats) }.sorted()[3]
    }

    func check(_ output: MTLBuffer, _ reference: MTLBuffer, _ count: Int,
               _ exact: Bool, _ absolute: Bool) -> String {
        let a = output.contents().assumingMemoryBound(to: Float.self)
        let b = reference.contents().assumingMemoryBound(to: Float.self)
        var diff = 0.0, norm = 0.0, maximum = 0.0
        var mismatches = 0
        for i in 0..<count {
            precondition(a[i].isFinite && b[i].isFinite)
            if a[i].bitPattern != b[i].bitPattern { mismatches += 1 }
            let delta = Double(a[i]) - Double(b[i])
            maximum = max(maximum, abs(delta))
            diff += delta * delta
            norm += Double(b[i]) * Double(b[i])
        }
        let rel = sqrt(diff / max(norm, 1e-30))
        let stats = "bit_mismatches=\(mismatches) rel_l2=\(rel) max_abs=\(maximum)"
        precondition(exact ? mismatches == 0 : (absolute ? maximum <= 2e-5 : rel < 5e-5), stats)
        return stats
    }

    func projection(_ root: URL, _ tag: String) throws {
        let dir = root.appendingPathComponent(tag)
        let p = plane(dir, "params", 32)
        let config = p.contents().assumingMemoryBound(to: UInt32.self)
        let rows = 256, cols = 768, experts = 3, batch = 8
        let bits = tag.hasSuffix("3") ? 3 : 4
        let folded = tag.hasPrefix("w80")
        let pairs = folded ? 6 - bits : 0
        let n = rows * experts * cols
        let bytes = folded ? (n / (2 * pairs) * (7 + 3 * pairs) + 7) / 8 : n * bits / 8
        let shape = [rows, cols, bits, pairs, experts, batch, bytes]
        for i in shape.indices { precondition(Int(config[i]) == shape[i]) }
        let route = plane(dir, "route", 4 * batch)
        for i in 0..<batch {
            precondition(Int(route.contents().assumingMemoryBound(to: UInt32.self)[i]) < experts)
        }
        let inputs = [
            p, plane(dir, "meta", folded ? 2 : n / 32),
            plane(dir, "raw", bytes), plane(dir, "scalar", folded ? 4 : 4 << bits),
            plane(dir, "polar", folded ? 640 : 8 << (2 * bits)),
            plane(dir, "signs", folded ? 4 : 4 * cols), plane(dir, "x", 4 * batch * cols), route
        ]
        let expected = plane(dir, "expected", 4 * batch * rows)
        let cases = [
            ("project_ordered", rows, MTLSize(width: rows, height: 1, depth: 1)),
            ("project_ordered", batch * rows, MTLSize(width: batch * rows, height: 1, depth: 1)),
            ("project_matrix", batch * rows, MTLSize(width: rows / 8, height: batch / 8, depth: experts))
        ]
        for (name, count, grid) in cases {
            let result = allocate(4 * count)
            let us = try run(name, inputs + [result], grid)
            let stats = check(result, expected, count, name == "project_ordered", false)
            print("swift \(tag) \(name) batch=\(count / rows) median_gpu_us=\(us) \(stats)")
        }
    }

    func attention(_ dir: URL) throws {
        let p = plane(dir, "params", 16)
        let dims = p.contents().assumingMemoryBound(to: UInt32.self)
        let n = 96, d = 64, size = 4 * n * d
        for (i, value) in [n, d, 64, 1].enumerated() { precondition(Int(dims[i]) == value) }
        let y = allocate(size), labels = allocate(4 * n)
        let inputs = [
            p, plane(dir, "q", size), plane(dir, "k", size), plane(dir, "v", size),
            plane(dir, "beta", 2 * d), plane(dir, "omega", 2 * d), plane(dir, "clock", 56 * n)
        ]
        let us = try run("attend_signed", inputs + [y, labels], MTLSize(width: n, height: 1, depth: 1))
        let expected = plane(dir, "label", 4 * n)
        precondition(memcmp(labels.contents(), expected.contents(), 4 * n) == 0)
        let stats = check(y, plane(dir, "expected", size), n * d, false, true)
        print("swift attend_signed median_gpu_us=\(us) labels_mismatched=0 \(stats)")
    }
}

guard ProcessInfo.processInfo.environment["ALLOW_DEVICE"] == "1",
      CommandLine.arguments.count == 4, let repeats = Int(CommandLine.arguments[3]) else {
    fatalError("Use the device benchmark launcher with explicit opt-in")
}
let bench = try Bench(CommandLine.arguments[1], repeats)
let root = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
for tag in ["lut3", "lut4", "w803", "w804"] { try bench.projection(root, tag) }
try bench.attention(root.appendingPathComponent("attn"))
