#import <Foundation/Foundation.h>
#import <OpenDirectory/OpenDirectory.h>

#include <cmath>
#include <cstdint>

extern "C" {

/// Verifies `password` directly against macOS OpenDirectory (`/Local/Default`) for `username`.
bool ufaceid_od_verify_password(const char *username, const uint8_t *pw, size_t len) {
    if (!username || !pw || len == 0 || len > 512) return false;
    @autoreleasepool {
        NSString *user = [NSString stringWithUTF8String:username];
        NSString *pass = [[NSString alloc] initWithBytes:pw length:len encoding:NSUTF8StringEncoding];
        if (!user.length || !pass.length) return false;

        NSError *err = nil;
        ODNode *node = [ODNode nodeWithSession:[ODSession defaultSession]
                                          type:kODNodeTypeLocalNodes
                                         error:&err];
        if (!node || err) return false;

        ODRecord *rec = [node recordWithRecordType:kODRecordTypeUsers
                                              name:user
                                        attributes:nil
                                             error:&err];
        if (!rec || err) return false;

        err = nil;
        return [rec verifyPassword:pass error:&err] && !err;
    }
}

/// Reads `dsAttrTypeNative:accountPolicyData -> passwordLastSetTime` as rounded Unix seconds.
/// Read-only metadata query (never touches failed-login counters). Returns `0` if unavailable.
int64_t ufaceid_od_password_last_set(const char *username) {
    if (!username) return 0;
    @autoreleasepool {
        NSString *user = [NSString stringWithUTF8String:username];
        if (!user.length) return 0;

        NSError *err = nil;
        ODNode *node = [ODNode nodeWithSession:[ODSession defaultSession]
                                          type:kODNodeTypeLocalNodes
                                         error:&err];
        if (!node || err) return 0;

        NSString *attr = @"dsAttrTypeNative:accountPolicyData";
        ODRecord *rec = [node recordWithRecordType:kODRecordTypeUsers
                                              name:user
                                        attributes:@[attr]
                                             error:&err];
        if (!rec || err) return 0;

        NSArray *vals = [rec valuesForAttribute:attr error:&err];
        if (err || vals.count == 0) return 0;

        id raw = vals.firstObject;
        NSData *plistData = nil;
        if ([raw isKindOfClass:[NSData class]]) {
            plistData = raw;
        } else if ([raw isKindOfClass:[NSString class]]) {
            plistData = [(NSString *)raw dataUsingEncoding:NSUTF8StringEncoding];
        }
        if (!plistData) return 0;

        id plist = [NSPropertyListSerialization propertyListWithData:plistData
                                                             options:NSPropertyListImmutable
                                                              format:nil
                                                               error:nil];
        if (![plist isKindOfClass:[NSDictionary class]]) return 0;

        id tsVal = ((NSDictionary *)plist)[@"passwordLastSetTime"];
        if ([tsVal isKindOfClass:[NSNumber class]]) {
            double secs = [(NSNumber *)tsVal doubleValue];
            if (std::isfinite(secs) && secs > 0.0) {
                return static_cast<int64_t>(std::llround(secs));
            }
        }
        return 0;
    }
}

} // extern "C"
