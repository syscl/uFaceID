#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

extern "C" {
// macOS libSystem Seatbelt entry point (present across macOS 11-27).
int sandbox_init(const char *profile, uint64_t flags, char **errorbuf);
void sandbox_free_error(char *errorbuf);
}

static std::string escape_sbpl(const char *raw) {
    std::string out;
    if (!raw) return out;
    for (const char *p = raw; *p; ++p) {
        if (*p == '\\' || *p == '"') {
            out.push_back('\\');
        }
        out.push_back(*p);
    }
    return out;
}

extern "C" {

/// Applies a surgical macOS Seatbelt confinement profile to `ufaceid-sensor` BEFORE
/// opening AVFoundation or ONNX Runtime:
///   - Denies all network access (zero exfiltration if ML/image parsing is compromised)
///   - Denies all access to `/var/lib/ufaceid` (vault & keys)
///   - Denies Keychain reads and writes to `$HOME`
///   - Denies spawning child executables (`process-exec*`)
///   - Preserves AVFoundation / CMIO / CoreML / ANE / Metal Mach services & `/var/folders` caches
/// Returns 0 on success, -1 on failure.
int32_t ufaceid_sensor_apply_sandbox() {
    const char *home = std::getenv("HOME");
    std::string sbpl = "(version 1)\n(allow default)\n";
    sbpl += "(deny network*)\n";
    sbpl += "(deny process-exec*)\n";
    sbpl += "(deny file-read* file-write* (subpath \"/var/lib/ufaceid\"))\n";
    sbpl += "(deny file-read* file-write* (subpath \"/Library/Keychains\"))\n";
    sbpl += "(deny file-write* (subpath \"/usr/local/share/ufaceid\"))\n";

    if (home && home[0] == '/') {
        std::string escHome = escape_sbpl(home);
        sbpl += "(deny file-write* (subpath \"" + escHome + "\"))\n";
        sbpl += "(deny file-read-data (subpath \"" + escHome + "/Library/Keychains\"))\n";
    }

    char *err = nullptr;
    int rc = sandbox_init(sbpl.c_str(), 0, &err);
    if (err) {
        sandbox_free_error(err);
    }
    return rc == 0 ? 0 : -1;
}

} // extern "C"
