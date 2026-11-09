import Foundation
import XCTest
@testable import ScanForge

final class HandheldUploadIdentityTests: XCTestCase {
    func testNewPCJobRetainsRecordingAndPreviousIdentity() throws {
        var info = HandheldInfo(bundleFolder: "original-recording", bundleState: .complete, sensor: "rear")
        info.durationS = 60
        var upload = HandheldUploadState()
        upload.jobID = "legacy-job"
        upload.fileID = "source-file"
        info.upload = upload
        info.pcJobID = "legacy-job"
        info.resultURL = URL(string: "https://example.test/job/legacy-job")
        info.prepareNewPCJob()
        XCTAssertEqual(info.bundleFolder, "original-recording")
        XCTAssertEqual(info.bundleState, .complete)
        XCTAssertEqual(info.durationS, 60)
        XCTAssertNil(info.upload)
        XCTAssertNil(info.pcJobID)
        XCTAssertNil(info.resultURL)
        XCTAssertEqual(info.previousPCJobs.first?.jobID, "legacy-job")
        XCTAssertEqual(info.previousPCJobs.first?.upload?.fileID, "source-file")
        let copy = try JSONDecoder().decode(HandheldInfo.self, from: JSONEncoder().encode(info))
        XCTAssertEqual(copy, info)
    }

    func testOldRecordingMetadataDecodesWithoutHistory() throws {
        let json = Data(#"{"bundleFolder":"old","bundleState":"complete","pcJobID":"saved"}"#.utf8)
        let info = try JSONDecoder().decode(HandheldInfo.self, from: json)
        XCTAssertEqual(info.pcJobID, "saved")
        XCTAssertTrue(info.previousPCJobs.isEmpty)
    }

    func testUnfinishedLegacyUploadIdentityIsAlsoRetained() {
        var info = HandheldInfo(bundleFolder: "partial-recording", bundleState: .interrupted)
        var upload = HandheldUploadState()
        upload.jobID = "unfinished-legacy-job"
        upload.bytesSent = 123
        info.upload = upload
        info.prepareNewPCJob()
        XCTAssertEqual(info.previousPCJobs.first?.jobID, "unfinished-legacy-job")
        XCTAssertEqual(info.previousPCJobs.first?.upload?.bytesSent, 123)
        XCTAssertEqual(info.bundleState, .interrupted)
        info.prepareNewPCJob()
        XCTAssertEqual(info.previousPCJobs.count, 1)
    }
}
