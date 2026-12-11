import AVFoundation
import Foundation
import Vision

// The Python launcher supplies an upright, square-pixel, constant-rate MP4.
let asset = AVURLAsset(url: URL(fileURLWithPath: CommandLine.arguments[1]))
let reader = try AVAssetReader(asset: asset)
guard let track = asset.tracks(withMediaType: .video).first else { fatalError("No video track") }
let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
])
reader.add(output)
guard reader.startReading() else { fatalError("Cannot start decoding") }
let request = VNDetectHumanBodyPoseRequest()
var frames = [[String: Any]]()
while let sample = output.copyNextSampleBuffer() {
    let time = CMSampleBufferGetPresentationTimeStamp(sample).seconds
    var joints = [String: [Float]]()
    try autoreleasepool {
        guard let pixel = CMSampleBufferGetImageBuffer(sample) else { return }
        let handler = VNImageRequestHandler(cvPixelBuffer: pixel, orientation: .up)
        try handler.perform([request])
        guard let pose = request.results?.first else { return }
        for name in pose.availableJointNames {
            let point = try pose.recognizedPoint(name)
            joints[name.rawValue.rawValue] = [Float(point.x), Float(1-point.y), point.confidence]
        }
    }
    frames.append(["time_s": time, "image_xy_conf": joints])
}
guard reader.status == .completed else { fatalError("Incomplete decode") }
let pose: [String: Any] = ["width": Int(track.naturalSize.width),
                           "height": Int(track.naturalSize.height), "frames": frames]
try JSONSerialization.data(withJSONObject: pose).write(
    to: URL(fileURLWithPath: CommandLine.arguments[2]), options: .atomic
)
