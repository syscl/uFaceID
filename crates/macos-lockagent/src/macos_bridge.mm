#define __STDC_WANT_LIB_EXT1__ 1
#import <ApplicationServices/ApplicationServices.h>
#import <Carbon/Carbon.h>
#import <Cocoa/Cocoa.h>
#import <CoreFoundation/CoreFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <QuartzCore/QuartzCore.h>
#import <Security/Security.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <notify.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

static constexpr CGEventFlags kInteractiveModifierMask =
    kCGEventFlagMaskCommand | kCGEventFlagMaskControl |
    kCGEventFlagMaskAlternate | kCGEventFlagMaskShift;

static bool is_session_locked_internal() {
    CFDictionaryRef dict = CGSessionCopyCurrentDictionary();
    if (!dict) return false;
    bool locked = false;
    CFTypeRef val = CFDictionaryGetValue(dict, CFSTR("CGSSessionScreenIsLocked"));
    if (val && CFGetTypeID(val) == CFBooleanGetTypeID()) {
        locked = CFBooleanGetValue(static_cast<CFBooleanRef>(val));
    }
    CFRelease(dict);
    return locked;
}

static bool is_apple_signed_loginwindow(pid_t pid) {
    if (pid <= 0 || pid == getpid()) return false;

    static SecRequirementRef loginwindowReq = nullptr;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        SecRequirementCreateWithString(
            CFSTR("anchor apple and identifier \"com.apple.loginwindow\""),
            kSecCSDefaultFlags,
            &loginwindowReq
        );
    });
    if (!loginwindowReq) return false;

    NSDictionary *attrs = @{ (__bridge NSString *)kSecGuestAttributePid : @(pid) };
    SecCodeRef guest = nullptr;
    if (SecCodeCopyGuestWithAttributes(nullptr, (__bridge CFDictionaryRef)attrs, kSecCSDefaultFlags, &guest) != errSecSuccess || !guest) {
        return false;
    }
    OSStatus ok = SecCodeCheckValidity(guest, kSecCSDefaultFlags, loginwindowReq);
    CFRelease(guest);
    return ok == errSecSuccess;
}

static AXUIElementRef copy_focused_ax_element(AXError *out_err) {
    AXUIElementRef sysWide = AXUIElementCreateSystemWide();
    if (!sysWide) {
        if (out_err) *out_err = kAXErrorFailure;
        return nullptr;
    }

    CFTypeRef focused = nullptr;
    AXError err = AXUIElementCopyAttributeValue(sysWide, kAXFocusedUIElementAttribute, &focused);
    if (err != kAXErrorSuccess || !focused) {
        CFTypeRef appRef = nullptr;
        if (AXUIElementCopyAttributeValue(sysWide, kAXFocusedApplicationAttribute, &appRef) == kAXErrorSuccess &&
            appRef && CFGetTypeID(appRef) == AXUIElementGetTypeID()) {
            err = AXUIElementCopyAttributeValue(
                static_cast<AXUIElementRef>(appRef),
                kAXFocusedUIElementAttribute,
                &focused
            );
            CFRelease(appRef);
        }
    }
    CFRelease(sysWide);
    if (out_err) *out_err = err;

    if (err != kAXErrorSuccess || !focused || CFGetTypeID(focused) != AXUIElementGetTypeID()) {
        if (focused) CFRelease(focused);
        return nullptr;
    }
    return static_cast<AXUIElementRef>(focused);
}

static bool verify_loginwindow_secure_field(bool require_empty, int32_t *out_reason, int32_t *out_ax_err) {
    if (out_ax_err) *out_ax_err = 0;
    if (!AXIsProcessTrusted()) {
        if (out_reason) *out_reason = -1; // not trusted
        return false;
    }
    if (!is_session_locked_internal()) {
        if (out_reason) *out_reason = -2; // not locked
        return false;
    }

    AXError axErr = kAXErrorSuccess;
    AXUIElementRef el = copy_focused_ax_element(&axErr);
    if (!el) {
        if (out_ax_err) *out_ax_err = static_cast<int32_t>(axErr);
        if (out_reason) *out_reason = -3; // no focused element
        return false;
    }

    pid_t pid = 0;
    if (AXUIElementGetPid(el, &pid) != kAXErrorSuccess || !is_apple_signed_loginwindow(pid)) {
        CFRelease(el);
        if (out_reason) *out_reason = -4; // not Apple-signed loginwindow
        return false;
    }

    CFTypeRef subrole = nullptr;
    CFTypeRef role = nullptr;
    bool isSecure = false;
    if (AXUIElementCopyAttributeValue(el, kAXSubroleAttribute, &subrole) == kAXErrorSuccess && subrole) {
        if (CFGetTypeID(subrole) == CFStringGetTypeID() &&
            CFEqual(subrole, kAXSecureTextFieldSubrole)) {
            isSecure = true;
        }
        CFRelease(subrole);
    }
    if (!isSecure && AXUIElementCopyAttributeValue(el, kAXRoleAttribute, &role) == kAXErrorSuccess && role) {
        if (CFGetTypeID(role) == CFStringGetTypeID() &&
            CFEqual(role, kAXSecureTextFieldSubrole)) {
            isSecure = true;
        }
        CFRelease(role);
    }
    if (!isSecure) {
        CFRelease(el);
        if (out_reason) *out_reason = -5; // not secure text field
        return false;
    }

    // Fail-closed enabled check: require explicit CFBoolean true.
    CFTypeRef enabledRef = nullptr;
    bool enabled = false;
    if (AXUIElementCopyAttributeValue(el, kAXEnabledAttribute, &enabledRef) == kAXErrorSuccess && enabledRef) {
        if (CFGetTypeID(enabledRef) == CFBooleanGetTypeID()) {
            enabled = CFBooleanGetValue(static_cast<CFBooleanRef>(enabledRef));
        }
        CFRelease(enabledRef);
    }
    if (!enabled) {
        CFRelease(el);
        if (out_reason) *out_reason = -6; // disabled or unreadable
        return false;
    }

    if (require_empty) {
        // Read ONLY integer count (never kAXValueAttribute).
        // Note: NSSecureTextField may omit kAXNumberOfCharactersAttribute; we supplement this
        // with HID keyDown timestamp checks in main.rs.
        CFTypeRef countRef = nullptr;
        if (AXUIElementCopyAttributeValue(el, kAXNumberOfCharactersAttribute, &countRef) == kAXErrorSuccess && countRef) {
            int count = 0;
            if (CFGetTypeID(countRef) == CFNumberGetTypeID()) {
                CFNumberGetValue(static_cast<CFNumberRef>(countRef), kCFNumberIntType, &count);
            }
            CFRelease(countRef);
            if (count > 0) {
                CFRelease(el);
                if (out_reason) *out_reason = -7; // user already typing
                return false;
            }
        }
    }

    CFRelease(el);
    if (out_reason) *out_reason = 0;
    return true;
}

static CGEventSourceRef make_clean_source() {
    CGEventSourceRef src = CGEventSourceCreate(kCGEventSourceStatePrivate);
    if (src) {
        if (CGEventSourceGetKeyboardType(src) == 0) {
            CGEventSourceRef hid = CGEventSourceCreate(kCGEventSourceStateHIDSystemState);
            if (hid) {
                uint32_t kt = CGEventSourceGetKeyboardType(hid);
                if (kt != 0) CGEventSourceSetKeyboardType(src, kt);
                CFRelease(hid);
            }
        }
        return src;
    }
    return CGEventSourceCreate(kCGEventSourceStateHIDSystemState);
}

static bool post_unicode_units(const UniChar *units, size_t count) {
    CGEventSourceRef src = make_clean_source();
    CGEventRef down = CGEventCreateKeyboardEvent(src, 0, true);
    CGEventRef up = CGEventCreateKeyboardEvent(src, 0, false);
    if (src) CFRelease(src);
    if (!down || !up) {
        if (down) CFRelease(down);
        if (up) CFRelease(up);
        return false;
    }

    CGEventSetFlags(down, 0);
    CGEventSetIntegerValueField(down, kCGKeyboardEventAutorepeat, 0);
    CGEventKeyboardSetUnicodeString(down, static_cast<UniCharCount>(count), units);
    CGEventPost(kCGHIDEventTap, down);

    usleep(2000);

    CGEventSetFlags(up, 0);
    CGEventPost(kCGHIDEventTap, up);

    CFRelease(down);
    CFRelease(up);
    return true;
}

static bool post_virtual_key(CGKeyCode keycode, CGEventFlags flags, useconds_t hold_us) {
    CGEventSourceRef src = make_clean_source();
    CGEventRef down = CGEventCreateKeyboardEvent(src, keycode, true);
    CGEventRef up = CGEventCreateKeyboardEvent(src, keycode, false);
    if (src) CFRelease(src);
    if (!down || !up) {
        if (down) CFRelease(down);
        if (up) CFRelease(up);
        return false;
    }

    CGEventSetFlags(down, flags);
    CGEventSetIntegerValueField(down, kCGKeyboardEventAutorepeat, 0);
    CGEventPost(kCGHIDEventTap, down);
    usleep(hold_us);
    // Always clear modifier flags on key-up so WindowServer's HIDSystemState never latches
    // synthetic Command/Shift flags into subsequent keystrokes or modifier-held checks.
    CGEventSetFlags(up, 0);
    CGEventPost(kCGHIDEventTap, up);

    CFRelease(down);
    CFRelease(up);
    return true;
}

static bool wait_modifiers_released(int max_ms) {
    int waited = 0;
    while (waited < max_ms) {
        CGEventFlags flags = CGEventSourceFlagsState(kCGEventSourceStateHIDSystemState);
        if ((flags & kInteractiveModifierMask) == 0) {
            return true;
        }
        usleep(15000);
        waited += 15;
    }
    return false;
}

static std::atomic<double> g_last_wake_media_time{0.0};
static std::atomic<bool> g_wake_pending{false};

static void record_wake_event() {
    g_last_wake_media_time.store(CACurrentMediaTime(), std::memory_order_release);
    g_wake_pending.store(true, std::memory_order_release);
}

static double iokit_hid_idle_seconds() {
    static io_service_t hid_service = IO_OBJECT_NULL;
    if (hid_service == IO_OBJECT_NULL) {
        hid_service = IOServiceGetMatchingService(
            kIOMainPortDefault,
            IOServiceMatching("IOHIDSystem")
        );
    }
    if (hid_service == IO_OBJECT_NULL) {
        return -1.0;
    }
    CFTypeRef prop = IORegistryEntryCreateCFProperty(
        hid_service,
        CFSTR("HIDIdleTime"),
        kCFAllocatorDefault,
        0
    );
    if (!prop) {
        return -1.0;
    }
    int64_t ns = -1;
    if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
        CFNumberGetValue(static_cast<CFNumberRef>(prop), kCFNumberSInt64Type, &ns);
    } else if (CFGetTypeID(prop) == CFDataGetTypeID() &&
               CFDataGetLength(static_cast<CFDataRef>(prop)) == sizeof(int64_t)) {
        std::memcpy(&ns, CFDataGetBytePtr(static_cast<CFDataRef>(prop)), sizeof(int64_t));
    }
    CFRelease(prop);
    if (ns < 0) {
        return -1.0;
    }
    return static_cast<double>(ns) / 1e9;
}

extern "C" {

void ufaceid_la_init() {
    @autoreleasepool {
        // Connect to WindowServer / HIServices so AXUIElement APIs work (without showing a Dock icon).
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];

        // Observe lid-open / system-wake / display-wake / screensaver-stop synchronously on the
        // main run loop (pumped non-blockingly inside `ufaceid_la_take_wake_event()`).
        static dispatch_once_t onceToken;
        dispatch_once(&onceToken, ^{
            NSNotificationCenter *wsnc = [[NSWorkspace sharedWorkspace] notificationCenter];
            for (NSNotificationName name in @[
                     NSWorkspaceDidWakeNotification,
                     NSWorkspaceScreensDidWakeNotification,
                 ]) {
                [wsnc addObserverForName:name
                                  object:nil
                                   queue:nil
                              usingBlock:^(NSNotification * _Nonnull note) {
                    (void)note;
                    record_wake_event();
                }];
            }

            [[NSDistributedNotificationCenter defaultCenter]
                addObserverForName:@"com.apple.screensaver.didstop"
                            object:nil
                             queue:nil
                        usingBlock:^(NSNotification * _Nonnull note) {
                (void)note;
                record_wake_event();
            }];
        });
    }
}

/// Pumps pending main-runloop wake notifications non-blockingly and returns `true` if a
/// system-wake (lid open), display-wake, or screensaver-stop fired within the last 4 seconds.
bool ufaceid_la_take_wake_event() {
    @autoreleasepool {
        for (int i = 0; i < 16; ++i) {
            CFRunLoopRunResult res = CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.0, true);
            if (res != kCFRunLoopRunHandledSource) {
                break;
            }
        }
    }
    if (!g_wake_pending.exchange(false, std::memory_order_acq_rel)) {
        return false;
    }
    double ts = g_last_wake_media_time.load(std::memory_order_acquire);
    double age = CACurrentMediaTime() - ts;
    return age >= 0.0 && age <= 4.0;
}

bool ufaceid_la_is_ax_trusted(bool prompt) {
    if (prompt) {
        NSDictionary *opts = @{ (__bridge NSString *)kAXTrustedCheckOptionPrompt : @YES };
        return AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)opts);
    }
    return AXIsProcessTrusted();
}

bool ufaceid_la_is_session_locked() {
    return is_session_locked_internal();
}

bool ufaceid_la_is_display_asleep() {
    return CGDisplayIsAsleep(CGMainDisplayID()) != 0;
}

double ufaceid_la_seconds_since_last_hid_input() {
    double a = CGEventSourceSecondsSinceLastEventType(kCGEventSourceStateHIDSystemState, kCGAnyInputEventType);
    double k = CGEventSourceSecondsSinceLastEventType(kCGEventSourceStateHIDSystemState, kCGEventKeyDown);
    double f = CGEventSourceSecondsSinceLastEventType(kCGEventSourceStateHIDSystemState, kCGEventFlagsChanged);
    double m = CGEventSourceSecondsSinceLastEventType(kCGEventSourceStateHIDSystemState, kCGEventMouseMoved);
    double l = CGEventSourceSecondsSinceLastEventType(kCGEventSourceStateHIDSystemState, kCGEventLeftMouseDown);
    double r = CGEventSourceSecondsSinceLastEventType(kCGEventSourceStateHIDSystemState, kCGEventRightMouseDown);
    double o = CGEventSourceSecondsSinceLastEventType(kCGEventSourceStateHIDSystemState, kCGEventOtherMouseDown);
    double s = CGEventSourceSecondsSinceLastEventType(kCGEventSourceStateHIDSystemState, kCGEventScrollWheel);
    double best = a;
    if (k < best) best = k;
    if (f < best) best = f;
    if (m < best) best = m;
    if (l < best) best = l;
    if (r < best) best = r;
    if (o < best) best = o;
    if (s < best) best = s;

    // Prefer real-time IOKit HIDIdleTime when available to avoid WindowServer's ~0.5s
    // timestamp quantization delay on physical keyboard/trackpad triggers.
    double iokit_idle = iokit_hid_idle_seconds();
    if (iokit_idle >= 0.0 && iokit_idle < best) {
        best = iokit_idle;
    }
    return best;
}

double ufaceid_la_seconds_since_last_keydown() {
    return CGEventSourceSecondsSinceLastEventType(kCGEventSourceStateHIDSystemState, kCGEventKeyDown);
}

int32_t ufaceid_la_preflight_loginwindow(int32_t *out_ax_err) {
    int32_t reason = 0;
    verify_loginwindow_secure_field(false, &reason, out_ax_err);
    return reason;
}

/// Injects UTF-16 password code units character-by-character into Apple-signed `com.apple.loginwindow`,
/// re-verifying focus before EVERY unit, and scrubs all transient buffers via `memset_s`.
/// When `clear_existing` is `true` (e.g. user pressed `q` or typed arbitrary characters like
/// `advgdtfewt` before/during face scan), clears the entire focused secure text field using
/// layout-independent Cocoa bindings (`Cmd+Right` -> `Cmd+Shift+Left` -> `Delete` -> `Cmd+Delete`)
/// before entering the escrowed password.
/// Returns 0 on success, negative error code on fail-closed abort.
int32_t ufaceid_la_inject_utf16(const uint16_t *units, size_t len, bool clear_existing) {
    if (!units || len == 0 || len > 512) return -10;

    int32_t reason = 0;
    if (!verify_loginwindow_secure_field(!clear_existing, &reason, nullptr)) {
        return reason;
    }
    if (!wait_modifiers_released(600)) {
        return -8; // modifiers held
    }

    // Copy into mlock'd buffer so secret never swaps to disk, and scrub unconditionally on exit.
    std::vector<UniChar> buf(len);
    std::memcpy(buf.data(), units, len * sizeof(UniChar));
    bool locked_mem = (mlock(buf.data(), len * sizeof(UniChar)) == 0);

    auto scrub = [&]() {
        memset_s(buf.data(), len * sizeof(UniChar), 0, len * sizeof(UniChar));
        if (locked_mem) munlock(buf.data(), len * sizeof(UniChar));
    };

    // Reveal hidden Touch ID Lock Screen password box cleanly with `'a'` so the secure text field
    // is visible and guaranteed non-empty before clearing and typing char #1.
    if (!verify_loginwindow_secure_field(false, &reason, nullptr)) {
        scrub();
        return reason;
    }
    UniChar revealChar = 0x0061;
    if (!post_unicode_units(&revealChar, 1)) {
        scrub();
        return -9;
    }
    usleep(90000);
    bool refocused = false;
    for (int waited = 0; waited <= 150; waited += 15) {
        if (verify_loginwindow_secure_field(false, &reason, nullptr)) {
            refocused = true;
            break;
        }
        usleep(15000);
    }
    if (!refocused) {
        scrub();
        return reason;
    }

    if (clear_existing) {
        // Clear arbitrary pre-existing input + our `'a'` reveal char on any keyboard layout:
        //   1. Cmd+RightArrow (`moveToRightEndOfLine:`)
        //   2. Cmd+Delete (`deleteToBeginningOfLine:`)
        //   3. Cmd+Shift+LeftArrow (`moveToLeftEndOfLineAndModifySelection:`)
        //   4. Plain Delete (`deleteBackward:`, flags = 0) LAST so HIDSystemState stays 0.
        if (!post_virtual_key(kVK_RightArrow, kCGEventFlagMaskCommand, 4000)) {
            scrub();
            return -9;
        }
        usleep(18000);
        if (!verify_loginwindow_secure_field(false, &reason, nullptr)) {
            scrub();
            return reason;
        }
        if (!post_virtual_key(kVK_Delete, kCGEventFlagMaskCommand, 4000)) {
            scrub();
            return -9;
        }
        usleep(18000);
        if (!verify_loginwindow_secure_field(false, &reason, nullptr)) {
            scrub();
            return reason;
        }
        if (!post_virtual_key(
                kVK_LeftArrow,
                kCGEventFlagMaskCommand | kCGEventFlagMaskShift,
                4000)) {
            scrub();
            return -9;
        }
        usleep(18000);
        if (!verify_loginwindow_secure_field(false, &reason, nullptr)) {
            scrub();
            return reason;
        }
        if (!post_virtual_key(kVK_Delete, 0, 4000)) {
            scrub();
            return -9;
        }
        usleep(25000);
        // Allow WindowServer's HIDSystemState modifier mask to settle cleanly to 0 before typing.
        if (!wait_modifiers_released(150)) {
            scrub();
            return -8;
        }
    } else {
        if (!post_virtual_key(kVK_Delete, 0, 4000)) {
            scrub();
            return -9;
        }
        usleep(30000);
    }

    // Inject per Unicode scalar (keeping UTF-16 surrogate pairs together), re-checking focus every step!
    size_t i = 0;
    while (i < len) {
        if (!verify_loginwindow_secure_field(false, &reason, nullptr)) {
            scrub();
            return reason;
        }
        if ((CGEventSourceFlagsState(kCGEventSourceStateHIDSystemState) & kInteractiveModifierMask) != 0) {
            scrub();
            return -8;
        }
        size_t step = 1;
        if (i + 1 < len && (buf[i] >= 0xD800 && buf[i] <= 0xDBFF) &&
            (buf[i + 1] >= 0xDC00 && buf[i + 1] <= 0xDFFF)) {
            step = 2;
        }
        if (!post_unicode_units(&buf[i], step)) {
            scrub();
            return -9;
        }
        usleep(6000);
        i += step;
    }

    scrub();
    usleep(55000);

    if (!verify_loginwindow_secure_field(false, &reason, nullptr)) {
        return reason;
    }
    if (!post_virtual_key(kVK_Return, 0, 10000)) {
        return -9;
    }
    return 0;
}

/// Shows a native macOS modal `NSAlert` with an `NSSecureTextField` after the user unlocks
/// so they can re-sync their changed macOS password without opening Terminal.
int32_t ufaceid_la_prompt_password_update(
    const char *username,
    const char *subtitle,
    uint8_t *out_buf,
    size_t cap
) {
    if (!out_buf || cap == 0) return -1;
    @autoreleasepool {
        NSString *user = username ? [NSString stringWithUTF8String:username] : @"your account";
        NSString *sub = (subtitle && subtitle[0] != '\0')
            ? [NSString stringWithUTF8String:subtitle]
            : [NSString stringWithFormat:
                @"Your macOS login password for \"%@\" changed. Enter your new password to re-sync uFaceID lock-screen unlock.",
                user];

        [NSApp activateIgnoringOtherApps:YES];

        NSAlert *alert = [[NSAlert alloc] init];
        alert.alertStyle = NSAlertStyleInformational;
        alert.messageText = @"Update uFaceID Lock-Screen Password";
        alert.informativeText = sub;
        NSImage *glyph = [[NSImage imageWithSystemSymbolName:@"faceid" accessibilityDescription:@"uFaceID"]
            imageWithSymbolConfiguration:[NSImageSymbolConfiguration configurationWithPointSize:42 weight:NSFontWeightRegular]];
        if (glyph) alert.icon = glyph;

        [alert addButtonWithTitle:@"Update Password"];
        [alert addButtonWithTitle:@"Later"];

        NSSecureTextField *field = [[NSSecureTextField alloc] initWithFrame:NSMakeRect(0, 0, 260, 24)];
        field.placeholderString = @"New macOS Password";
        alert.accessoryView = field;
        alert.window.initialFirstResponder = field;
        [alert.window makeKeyAndOrderFront:nil];

        NSModalResponse resp = [alert runModal];
        NSString *entered = field.stringValue;
        field.stringValue = @"";

        if (resp != NSAlertFirstButtonReturn || entered.length == 0) {
            return 0;
        }
        NSUInteger used = 0;
        BOOL ok = [entered getBytes:out_buf
                          maxLength:cap
                         usedLength:&used
                           encoding:NSUTF8StringEncoding
                            options:0
                              range:NSMakeRange(0, entered.length)
                     remainingRange:nullptr];
        if (!ok || used == 0 || used > cap) {
            memset_s(out_buf, cap, 0, cap);
            return -2;
        }
        return static_cast<int32_t>(used);
    }
}

} // extern "C"
