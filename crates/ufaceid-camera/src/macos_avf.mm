#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreMediaIO/CMIOHardware.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr int32_t CAM_OK = 0;
static constexpr int32_t CAM_ERR_INIT = -1;
static constexpr int32_t CAM_ERR_PERMISSION = -2;
static constexpr int32_t CAM_ERR_NO_DEVICE = -3;
static constexpr int32_t CAM_ERR_TIMEOUT = -4;

static constexpr uint32_t kTransportBuiltIn = 0x626c746e;  // 'bltn'
static constexpr uint32_t kTransportPCI     = 0x70636920;  // 'pci '
static constexpr uint32_t kTransportUSB     = 0x75736220;  // 'usb '
static constexpr uint32_t kTransportVirtual = 0x76697274;  // 'virt'
static constexpr uint32_t kTransportWireless= 0x77726c73;  // 'wrls'
static constexpr uint32_t kTransportNetwork = 0x6e74776b;  // 'ntwk'
static constexpr uint32_t kTransportAirPlay = 0x61697270;  // 'airp'
static constexpr uint32_t kTransportOther   = 0x6f746872;  // 'othr'

/// Fail-closed CoreMediaIO verification for a candidate `AVCaptureDevice`.
/// Rejects virtual, wireless, network, Continuity, and third-party DAL plug-in cameras.
static bool is_trusted_physical_cmio_device(AVCaptureDevice *device, bool allow_usb_apple) {
    if (!device || !device.isConnected || device.isSuspended) return false;

    NSString *uniqueID = device.uniqueID;
    if (!uniqueID || uniqueID.length == 0) return false;

    // Reject Continuity Camera explicitly (requires `NSCameraUseContinuityCameraDeviceType = true`
    // in Info.plist so macOS does not disguise Continuity Camera as BuiltInWideAngleCamera).
    if (@available(macOS 14.0, *)) {
        if ([device.deviceType isEqualToString:AVCaptureDeviceTypeContinuityCamera]) {
            return false;
        }
    }

    NSString *lowerName = device.localizedName ? device.localizedName.lowercaseString : @"";
    if ([lowerName containsString:@"virtual"] || [lowerName containsString:@"obs "] ||
        [lowerName containsString:@"iphone"] || [lowerName containsString:@"ipad"]) {
        return false;
    }

    CMIOObjectPropertyAddress listAddr = {
        kCMIOHardwarePropertyDevices,
        kCMIOObjectPropertyScopeGlobal,
        kCMIOObjectPropertyElementMain
    };
    UInt32 dataSize = 0;
    if (CMIOObjectGetPropertyDataSize(kCMIOObjectSystemObject, &listAddr, 0, nullptr, &dataSize) != noErr || dataSize == 0) {
        return false; // fail-closed
    }
    size_t count = dataSize / sizeof(CMIODeviceID);
    std::vector<CMIODeviceID> devices(count);
    UInt32 used = 0;
    if (CMIOObjectGetPropertyData(kCMIOObjectSystemObject, &listAddr, 0, nullptr, dataSize, &used, devices.data()) != noErr) {
        return false; // fail-closed
    }

    CMIOObjectPropertyAddress uidAddr = {
        kCMIODevicePropertyDeviceUID,
        kCMIOObjectPropertyScopeGlobal,
        kCMIOObjectPropertyElementMain
    };
    CMIOObjectPropertyAddress transportAddr = {
        kCMIODevicePropertyTransportType,
        kCMIOObjectPropertyScopeGlobal,
        kCMIOObjectPropertyElementMain
    };
    CMIOObjectPropertyAddress pluginAddr = {
        kCMIODevicePropertyPlugIn,
        kCMIOObjectPropertyScopeGlobal,
        kCMIOObjectPropertyElementMain
    };
    CMIOObjectPropertyAddress bundleAddr = {
        kCMIOPlugInPropertyBundleID,
        kCMIOObjectPropertyScopeGlobal,
        kCMIOObjectPropertyElementMain
    };

    for (CMIODeviceID devID : devices) {
        CFStringRef cfUID = nullptr;
        UInt32 uidUsed = 0;
        if (CMIOObjectGetPropertyData(devID, &uidAddr, 0, nullptr, sizeof(cfUID), &uidUsed, &cfUID) != noErr || !cfUID) {
            continue;
        }
        NSString *devUID = CFBridgingRelease(cfUID);
        if (![devUID isEqualToString:uniqueID]) {
            continue;
        }

        // Verify CMIO DAL plug-in bundle ID when exposed: must be com.apple.* and not Continuity.
        CMIOObjectID plugInID = kCMIOObjectUnknown;
        UInt32 pUsed = 0;
        if (CMIOObjectGetPropertyData(devID, &pluginAddr, 0, nullptr, sizeof(plugInID), &pUsed, &plugInID) == noErr &&
            plugInID != kCMIOObjectUnknown) {
            CFStringRef cfBundle = nullptr;
            UInt32 bUsed = 0;
            if (CMIOObjectGetPropertyData(plugInID, &bundleAddr, 0, nullptr, sizeof(cfBundle), &bUsed, &cfBundle) == noErr && cfBundle) {
                NSString *bundleID = CFBridgingRelease(cfBundle);
                if (![bundleID hasPrefix:@"com.apple."] ||
                    [bundleID containsString:@"ContinuityCapture"] ||
                    [bundleID containsString:@"iOSScreenCapture"]) {
                    return false;
                }
            }
        }

        UInt32 transport = 0;
        UInt32 tUsed = 0;
        if (CMIOObjectGetPropertyData(devID, &transportAddr, 0, nullptr, sizeof(transport), &tUsed, &transport) != noErr) {
            return false; // fail-closed
        }

        if (transport == kTransportVirtual || transport == kTransportWireless ||
            transport == kTransportNetwork || transport == kTransportAirPlay ||
            transport == kTransportOther) {
            return false;
        }

        if (transport == kTransportBuiltIn || transport == kTransportPCI) {
            return true;
        }
        if (allow_usb_apple && transport == kTransportUSB &&
            [device.manufacturer isEqualToString:@"Apple Inc."]) {
            return true;
        }
        return false;
    }
    return false; // fail-closed if device UID was not found in CMIO
}

static AVCaptureDevice *select_physical_camera() {
    // Fast path: query the built-in camera directly first so macOS does NOT spin up
    // External / Continuity Camera Bluetooth+Wi-Fi discovery (~160 ms saved per unlock!).
    // Allow `Apple Inc.` USB transport on BuiltInWideAngleCamera for pre-T2 Intel Macs whose
    // internal FaceTime HD camera is attached over the internal USB bus.
    AVCaptureDevice *builtIn = [AVCaptureDevice
        defaultDeviceWithDeviceType:AVCaptureDeviceTypeBuiltInWideAngleCamera
                          mediaType:AVMediaTypeVideo
                           position:AVCaptureDevicePositionUnspecified];
    if (builtIn && is_trusted_physical_cmio_device(builtIn, true)) {
        return builtIn;
    }

    // Fallback (e.g. Mac mini / Mac Studio / Mac Pro with an Apple Studio Display camera):
    NSMutableArray<AVCaptureDeviceType> *types =
        [NSMutableArray arrayWithObject:AVCaptureDeviceTypeBuiltInWideAngleCamera];
    if (@available(macOS 14.0, *)) {
        [types addObject:AVCaptureDeviceTypeExternal];
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        [types addObject:AVCaptureDeviceTypeExternalUnknown];
#pragma clang diagnostic pop
    }
    AVCaptureDeviceDiscoverySession *discovery =
        [AVCaptureDeviceDiscoverySession discoverySessionWithDeviceTypes:types
                                                               mediaType:AVMediaTypeVideo
                                                                position:AVCaptureDevicePositionUnspecified];
    AVCaptureDevice *appleExternalFallback = nil;
    for (AVCaptureDevice *dev in discovery.devices) {
        if ([dev.deviceType isEqualToString:AVCaptureDeviceTypeBuiltInWideAngleCamera] &&
            is_trusted_physical_cmio_device(dev, false)) {
            return dev;
        }
        if (!appleExternalFallback && is_trusted_physical_cmio_device(dev, true)) {
            appleExternalFallback = dev;
        }
    }
    return appleExternalFallback;
}

@interface UFCameraDelegate : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property (nonatomic, strong) NSCondition *cond;
@property (nonatomic, assign) uint64_t seq;
@property (nonatomic, assign) uint32_t width;
@property (nonatomic, assign) uint32_t height;
@property (nonatomic, assign) uint8_t *rgbBuf;
@property (nonatomic, assign) size_t rgbLen;
@property (nonatomic, assign) BOOL closed;
@end

@implementation UFCameraDelegate

- (instancetype)init {
    self = [super init];
    if (self) {
        _cond = [[NSCondition alloc] init];
        _seq = 0;
        _width = 0;
        _height = 0;
        _rgbBuf = nullptr;
        _rgbLen = 0;
        _closed = NO;
    }
    return self;
}

- (void)dealloc {
    if (_rgbBuf) {
        std::free(_rgbBuf);
        _rgbBuf = nullptr;
    }
}

- (void)captureOutput:(AVCaptureOutput *)output
didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
       fromConnection:(AVCaptureConnection *)connection {
    (void)output;
    (void)connection;
    CVImageBufferRef pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!pixelBuffer) return;

    if (CVPixelBufferGetPixelFormatType(pixelBuffer) != kCVPixelFormatType_32BGRA) {
        return;
    }
    if (CVPixelBufferLockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
        return;
    }

    const size_t w = CVPixelBufferGetWidth(pixelBuffer);
    const size_t h = CVPixelBufferGetHeight(pixelBuffer);
    const size_t bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer);
    const uint8_t *base = static_cast<const uint8_t *>(CVPixelBufferGetBaseAddress(pixelBuffer));

    if (base && w > 0 && h > 0 && w <= 8192 && h <= 8192 && bytesPerRow >= w * 4) {
        const size_t needed = w * h * 3;
        [_cond lock];
        if (!_closed) {
            if (_rgbLen != needed || !_rgbBuf) {
                if (_rgbBuf) std::free(_rgbBuf);
                _rgbBuf = static_cast<uint8_t *>(std::malloc(needed));
                _rgbLen = _rgbBuf ? needed : 0;
            }
            if (_rgbBuf) {
                for (size_t y = 0; y < h; ++y) {
                    const uint8_t *src = base + y * bytesPerRow;
                    uint8_t *dst = _rgbBuf + y * w * 3;
                    for (size_t x = 0; x < w; ++x) {
                        // BGRA -> RGB
                        dst[0] = src[2];
                        dst[1] = src[1];
                        dst[2] = src[0];
                        src += 4;
                        dst += 3;
                    }
                }
                _width = static_cast<uint32_t>(w);
                _height = static_cast<uint32_t>(h);
                _seq += 1;
                [_cond broadcast];
            }
        }
        [_cond unlock];
    }

    CVPixelBufferUnlockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
}

@end

struct MacCamContext {
    AVCaptureSession *session;
    UFCameraDelegate *delegate;
    dispatch_queue_t queue;
    uint64_t lastDeliveredSeq;
};

extern "C" {

/// Discovery-only helper (never activates camera LED): writes the selected physical camera's
/// localized name into `out_buf` and returns 1 if a trusted physical camera was found, 0 otherwise.
int32_t ufaceid_cam_selected_device_name(char *out_buf, size_t cap) {
    if (!out_buf || cap == 0) return 0;
    out_buf[0] = '\0';
    @autoreleasepool {
        AVCaptureDevice *dev = select_physical_camera();
        if (!dev || !dev.localizedName || !dev.localizedName.UTF8String) {
            return 0;
        }
        std::strncpy(out_buf, dev.localizedName.UTF8String, cap - 1);
        out_buf[cap - 1] = '\0';
        return 1;
    }
}

/// Requests macOS Camera TCC permission ONLY if currently `NotDetermined` (never turns on LED).
/// Returns 1 if authorized, 0 otherwise.
int32_t ufaceid_cam_ensure_permission() {
    @autoreleasepool {
        AVAuthorizationStatus status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
        if (status == AVAuthorizationStatusAuthorized) {
            return 1;
        }
        if (status == AVAuthorizationStatusDenied || status == AVAuthorizationStatusRestricted) {
            return 0;
        }
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block BOOL granted = NO;
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo completionHandler:^(BOOL ok) {
            granted = ok;
            dispatch_semaphore_signal(sem);
        }];
        dispatch_time_t deadline = dispatch_time(DISPATCH_TIME_NOW, 60LL * NSEC_PER_SEC);
        if (dispatch_semaphore_wait(sem, deadline) != 0) {
            return 0;
        }
        return granted ? 1 : 0;
    }
}

int32_t ufaceid_cam_open(void **out_handle) {
    if (!out_handle) return CAM_ERR_INIT;
    *out_handle = nullptr;

    @autoreleasepool {
        AVAuthorizationStatus status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
        if (status == AVAuthorizationStatusDenied || status == AVAuthorizationStatusRestricted) {
            return CAM_ERR_PERMISSION;
        }
        if (status == AVAuthorizationStatusNotDetermined) {
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            __block BOOL granted = NO;
            [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo completionHandler:^(BOOL ok) {
                granted = ok;
                dispatch_semaphore_signal(sem);
            }];
            dispatch_time_t deadline = dispatch_time(DISPATCH_TIME_NOW, 30LL * NSEC_PER_SEC);
            if (dispatch_semaphore_wait(sem, deadline) != 0 || !granted) {
                return CAM_ERR_PERMISSION;
            }
        }

        AVCaptureDevice *device = select_physical_camera();
        if (!device) {
            return CAM_ERR_NO_DEVICE;
        }

        NSError *err = nil;
        AVCaptureDeviceInput *input = [AVCaptureDeviceInput deviceInputWithDevice:device error:&err];
        if (!input || err) {
            return CAM_ERR_INIT;
        }

        AVCaptureSession *session = [[AVCaptureSession alloc] init];
        [session beginConfiguration];
        if (![session canAddInput:input]) {
            [session commitConfiguration];
            return CAM_ERR_INIT;
        }
        [session addInput:input];

        // Capture at native 1080p (`1920x1080`) when supported so alignment and high-frequency
        // 2D PAD crops retain full optical sharpness (falling back cleanly to 720p -> 480p).
        if ([session canSetSessionPreset:AVCaptureSessionPreset1920x1080]) {
            session.sessionPreset = AVCaptureSessionPreset1920x1080;
        } else if ([session canSetSessionPreset:AVCaptureSessionPreset1280x720]) {
            session.sessionPreset = AVCaptureSessionPreset1280x720;
        } else if ([session canSetSessionPreset:AVCaptureSessionPreset640x480]) {
            session.sessionPreset = AVCaptureSessionPreset640x480;
        }

        AVCaptureVideoDataOutput *output = [[AVCaptureVideoDataOutput alloc] init];
        output.alwaysDiscardsLateVideoFrames = YES;
        output.videoSettings = @{
            (NSString *)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA)
        };

        UFCameraDelegate *delegate = [[UFCameraDelegate alloc] init];
        dispatch_queue_t queue = dispatch_queue_create("io.ufaceid.camera", DISPATCH_QUEUE_SERIAL);
        [output setSampleBufferDelegate:delegate queue:queue];

        if (![session canAddOutput:output]) {
            [session commitConfiguration];
            return CAM_ERR_INIT;
        }
        [session addOutput:output];
        [session commitConfiguration];
        [session startRunning];

        auto *ctx = new MacCamContext{session, delegate, queue, 0};
        *out_handle = ctx;
        return CAM_OK;
    }
}

int32_t ufaceid_cam_grab(
    void *handle,
    uint32_t timeout_ms,
    uint32_t *out_width,
    uint32_t *out_height,
    uint8_t **out_rgb,
    size_t *out_len
) {
    if (!handle || !out_width || !out_height || !out_rgb || !out_len) {
        return CAM_ERR_INIT;
    }
    *out_rgb = nullptr;
    *out_len = 0;

    @autoreleasepool {
        auto *ctx = static_cast<MacCamContext *>(handle);
        UFCameraDelegate *d = ctx->delegate;
        NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:(double)timeout_ms / 1000.0];

        [d.cond lock];
        while (!d.closed && d.seq <= ctx->lastDeliveredSeq) {
            if (![d.cond waitUntilDate:deadline]) {
                break;
            }
        }
        if (d.closed || d.seq <= ctx->lastDeliveredSeq || !d.rgbBuf || d.rgbLen == 0) {
            [d.cond unlock];
            return CAM_ERR_TIMEOUT;
        }

        uint8_t *copy = static_cast<uint8_t *>(std::malloc(d.rgbLen));
        if (!copy) {
            [d.cond unlock];
            return CAM_ERR_INIT;
        }
        std::memcpy(copy, d.rgbBuf, d.rgbLen);
        *out_width = d.width;
        *out_height = d.height;
        *out_rgb = copy;
        *out_len = d.rgbLen;
        ctx->lastDeliveredSeq = d.seq;
        [d.cond unlock];
        return CAM_OK;
    }
}

void ufaceid_cam_free_buf(uint8_t *ptr) {
    if (ptr) std::free(ptr);
}

void ufaceid_cam_close(void *handle) {
    if (!handle) return;
    @autoreleasepool {
        auto *ctx = static_cast<MacCamContext *>(handle);
        [ctx->delegate.cond lock];
        ctx->delegate.closed = YES;
        [ctx->delegate.cond broadcast];
        [ctx->delegate.cond unlock];

        if (ctx->session.isRunning) {
            [ctx->session stopRunning];
        }
        ctx->session = nil;
        ctx->delegate = nil;
        ctx->queue = nil;
        delete ctx;
    }
}

} // extern "C"
