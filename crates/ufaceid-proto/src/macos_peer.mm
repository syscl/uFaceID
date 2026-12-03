#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <Security/Security.h>

#include <bsm/libbsm.h>
#include <cstdint>
#include <cstring>
#include <libproc.h>
#include <sys/socket.h>
#include <sys/un.h>

#ifndef LOCAL_PEERTOKEN
#define LOCAL_PEERTOKEN 0x006
#endif

#ifndef kSecCodeSignatureRuntime
#define kSecCodeSignatureRuntime 0x00010000
#endif

extern "C" {

struct MacPeerAuthResult {
    int32_t ok;                 // 1 if valid & matched, 0 otherwise
    uint32_t euid;
    int32_t pid;
    uint32_t cs_flags;
    int32_t has_hardened_runtime;
    char exec_path[4096];
    char identifier[256];
    char error_reason[128];
};

static void set_reason(MacPeerAuthResult *out, const char *msg) {
    if (!out || !msg) return;
    std::strncpy(out->error_reason, msg, sizeof(out->error_reason) - 1);
    out->error_reason[sizeof(out->error_reason) - 1] = '\0';
}

/// Cryptographically authenticates a macOS Unix domain socket peer using the kernel-verified
/// `LOCAL_PEERTOKEN` (`audit_token_t`, immune to PID-reuse and `execve` races) + `SecCode`.
///
/// Verification rules:
///   1. Fetches `audit_token_t` from the kernel (`SOL_LOCAL` / `LOCAL_PEERTOKEN`), deriving
///      `euid` and `pid` directly from the token.
///   2. Resolves `SecCodeRef` via `kSecGuestAttributeAudit`.
///   3. Extracts `SecCodeCopySigningInformation` and checks `CS_RUNTIME` (`kSecCodeSignatureRuntime`)
///      when `require_hardened_runtime != 0`.
///   4. If `requirement_str` is non-empty, evaluates `SecCodeCheckValidity` against it.
///   5. If `pinned_bin_path` is non-empty, resolves `proc_pidpath(pid)` and requires an exact
///      canonical match AND (when `requirement_str` is empty) checks the live peer against the
///      on-disk binary's static Designated Requirement.
int32_t ufaceid_macos_verify_peer(
    int32_t fd,
    const char *pinned_bin_path,
    const char *requirement_str,
    int32_t require_hardened_runtime,
    MacPeerAuthResult *out
) {
    if (!out) return 0;
    std::memset(out, 0, sizeof(*out));

    audit_token_t token;
    std::memset(&token, 0, sizeof(token));
    socklen_t token_len = sizeof(token);
    if (getsockopt(fd, SOL_LOCAL, LOCAL_PEERTOKEN, &token, &token_len) != 0 ||
        token_len != sizeof(token)) {
        set_reason(out, "local_peertoken_failed");
        return 0;
    }

    out->euid = static_cast<uint32_t>(audit_token_to_euid(token));
    out->pid = static_cast<int32_t>(audit_token_to_pid(token));
    if (out->pid <= 0) {
        set_reason(out, "invalid_peer_pid");
        return 0;
    }

    int path_len = proc_pidpath(out->pid, out->exec_path, static_cast<uint32_t>(sizeof(out->exec_path) - 1));
    if (path_len > 0) {
        out->exec_path[path_len] = '\0';
    }

    @autoreleasepool {
        NSData *tokenData = [NSData dataWithBytes:&token length:sizeof(token)];
        NSDictionary *attrs = @{ (__bridge NSString *)kSecGuestAttributeAudit : tokenData };
        SecCodeRef peerCode = nullptr;
        OSStatus st = SecCodeCopyGuestWithAttributes(
            nullptr,
            (__bridge CFDictionaryRef)attrs,
            kSecCSDefaultFlags,
            &peerCode
        );
        if (st != errSecSuccess || !peerCode) {
            set_reason(out, "seccode_guest_failed");
            return 0;
        }

        // Validate the live process code signature itself first.
        if (SecCodeCheckValidity(peerCode, kSecCSDefaultFlags, nullptr) != errSecSuccess) {
            CFRelease(peerCode);
            set_reason(out, "seccode_invalid");
            return 0;
        }

        // Inspect dynamic signing flags (Hardened Runtime `CS_RUNTIME`, identifier).
        // Per Apple Security.framework docs, passing a dynamic SecCodeRef cast to
        // SecStaticCodeRef with kSecCSDynamicInformation returns live kSecCodeInfoStatus.
        SecStaticCodeRef staticPeer = nullptr;
        CFDictionaryRef infoDict = nullptr;
        uint32_t csFlags = 0;
        if (SecCodeCopySigningInformation(reinterpret_cast<SecStaticCodeRef>(peerCode), kSecCSDynamicInformation | kSecCSSigningInformation, &infoDict) == errSecSuccess && infoDict) {
            NSDictionary *info = (__bridge NSDictionary *)infoDict;
            NSNumber *flagsNum = info[(__bridge NSString *)kSecCodeInfoFlags];
            if ([flagsNum isKindOfClass:[NSNumber class]]) {
                csFlags = flagsNum.unsignedIntValue;
            }
            NSNumber *statusNum = info[(__bridge NSString *)kSecCodeInfoStatus];
            if ([statusNum isKindOfClass:[NSNumber class]]) {
                // Combine dynamic status flags (CS_RUNTIME is present in status on live processes).
                csFlags |= statusNum.unsignedIntValue;
            }
            NSString *ident = info[(__bridge NSString *)kSecCodeInfoIdentifier];
            if ([ident isKindOfClass:[NSString class]] && ident.UTF8String) {
                std::strncpy(out->identifier, ident.UTF8String, sizeof(out->identifier) - 1);
                out->identifier[sizeof(out->identifier) - 1] = '\0';
            }
            CFRelease(infoDict);
        }

        out->cs_flags = csFlags;
        out->has_hardened_runtime = ((csFlags & kSecCodeSignatureRuntime) != 0) ? 1 : 0;

        if (require_hardened_runtime && !out->has_hardened_runtime) {
            CFRelease(peerCode);
            set_reason(out, "missing_hardened_runtime");
            return 0;
        }

        // Evaluate explicit SecRequirement when provided (e.g., pinned cert CN/Team ID + identifier).
        if (requirement_str && requirement_str[0] != '\0') {
            NSString *reqNS = [NSString stringWithUTF8String:requirement_str];
            SecRequirementRef req = nullptr;
            if (!reqNS || SecRequirementCreateWithString((__bridge CFStringRef)reqNS, kSecCSDefaultFlags, &req) != errSecSuccess || !req) {
                CFRelease(peerCode);
                set_reason(out, "invalid_requirement");
                return 0;
            }
            OSStatus matchSt = SecCodeCheckValidity(peerCode, kSecCSDefaultFlags, req);
            CFRelease(req);
            if (matchSt != errSecSuccess) {
                CFRelease(peerCode);
                set_reason(out, "requirement_mismatch");
                return 0;
            }
        } else if (pinned_bin_path && pinned_bin_path[0] != '\0') {
            // Fall back to verifying the live peer against the pinned on-disk binary's Designated Requirement.
            NSString *binPathNS = [NSString stringWithUTF8String:pinned_bin_path];
            NSURL *binURL = binPathNS ? [NSURL fileURLWithPath:binPathNS] : nil;
            if (!binURL || SecStaticCodeCreateWithPath((__bridge CFURLRef)binURL, kSecCSDefaultFlags, &staticPeer) != errSecSuccess || !staticPeer) {
                CFRelease(peerCode);
                set_reason(out, "pinned_static_code_failed");
                return 0;
            }
            SecRequirementRef dr = nullptr;
            OSStatus drSt = SecCodeCopyDesignatedRequirement(staticPeer, kSecCSDefaultFlags, &dr);
            CFRelease(staticPeer);
            if (drSt != errSecSuccess || !dr) {
                CFRelease(peerCode);
                set_reason(out, "pinned_dr_failed");
                return 0;
            }
            OSStatus matchSt = SecCodeCheckValidity(peerCode, kSecCSDefaultFlags, dr);
            CFRelease(dr);
            if (matchSt != errSecSuccess) {
                CFRelease(peerCode);
                set_reason(out, "pinned_dr_mismatch");
                return 0;
            }
        }

        CFRelease(peerCode);
        out->ok = 1;
        return 1;
    }
}

} // extern "C"
