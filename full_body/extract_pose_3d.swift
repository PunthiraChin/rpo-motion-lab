import AVFoundation
import Foundation
import Vision

// The launcher supplies an upright constant-rate video.
let asset = AVURLAsset(url: URL(fileURLWithPath: CommandLine.arguments[1]))
let reader = try AVAssetReader(asset: asset)
guard let track = asset.tracks(withMediaType: .video).first else {
    fatalError("No video track")
}
let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
])
reader.add(output)
guard reader.startReading() else { fatalError("Cannot start decoding") }

let names: [VNHumanBodyPose3DObservation.JointName] = [
    .root, .spine, .centerShoulder, .centerHead, .topHead,
    .leftShoulder, .leftElbow, .leftWrist, .leftHip, .leftKnee, .leftAnkle,
    .rightShoulder, .rightElbow, .rightWrist, .rightHip, .rightKnee, .rightAnkle
]
let keys = [
    "root", "spine", "centerShoulder", "centerHead", "topHead",
    "leftShoulder", "leftElbow", "leftWrist", "leftHip", "leftKnee", "leftAnkle",
    "rightShoulder", "rightElbow", "rightWrist", "rightHip", "rightKnee", "rightAnkle"
]
let request = VNDetectHumanBodyPose3DRequest()
var frames = [[String: Any]]()
while let sample = output.copyNextSampleBuffer() {
    let time = CMSampleBufferGetPresentationTimeStamp(sample).seconds
    let joints: [String: [Float]]? = try autoreleasepool {
        guard let pixel = CMSampleBufferGetImageBuffer(sample) else { return nil }
        let handler = VNImageRequestHandler(cvPixelBuffer: pixel, orientation: .up)
        try handler.perform([request])
        guard let pose = request.results?.first else { return nil }
        var points = [String: [Float]]()
        for (name, key) in zip(names, keys) {
            let translation = try pose.cameraRelativePosition(name).columns.3
            guard translation.x.isFinite, translation.y.isFinite, translation.z.isFinite else {
                return nil
            }
            points[key] = [translation.x, translation.y, translation.z]
        }
        return points
    }
    var frame: [String: Any] = ["time_s": time]
    if let joints { frame["camera_xyz_m"] = joints }
    frames.append(frame)
}
guard reader.status == .completed else { fatalError("Incomplete decode") }
let result: [String: Any] = ["estimator": "Apple Vision 3D", "frames": frames]
try JSONSerialization.data(withJSONObject: result).write(
    to: URL(fileURLWithPath: CommandLine.arguments[2]), options: .atomic
)
