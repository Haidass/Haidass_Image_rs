#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <CommonCrypto/CommonDigest.h>

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static BOOL validRange(uint64_t offset, uint64_t count, uint64_t length) {
    return offset <= length && count <= length - offset;
}

static uint64_t readU64(const uint8_t *bytes) {
    uint64_t result;
    memcpy(&result, bytes, sizeof(result));
    return result;
}

static BOOL copyData(uint8_t *out, uint64_t length, uint64_t offset,
                     NSString *encoded, uint64_t size) {
    NSData *data = [[NSData alloc] initWithBase64EncodedString:encoded options:0];
    if (!data || data.length != size || !validRange(offset, size, length)) {
        return NO;
    }
    memcpy(out + offset, data.bytes, size);
    return YES;
}

static BOOL writeTensor(NSData *model, NSDictionary *tensor, uint8_t *dest, uint64_t length) {
    if (!tensor) {
        return NO;
    }
    uint64_t offset = [tensor[@"offset"] unsignedLongLongValue];
    uint64_t count = [tensor[@"nbytes"] unsignedLongLongValue];
    if (offset % 64 || !validRange(offset, count, model.length)) {
        return NO;
    }
    const uint8_t *data = (const uint8_t *)model.bytes + offset;
    NSArray *shape = tensor[@"shape"];
    __fp16 *out = (__fp16 *)dest;
    NSString *dtype = tensor[@"dtype"];
    NSUInteger n = [shape.firstObject unsignedIntegerValue];
    if ([dtype isEqualToString:@"F32"]) {
        NSUInteger total = 0;
        if (shape.count == 1 && n == 128) {
            total = n;
        } else if (shape.count == 2) {
            NSUInteger k = [shape[1] unsignedIntegerValue];
            if (n > 0 && k > 0 && n <= 6912 && k <= 3456) {
                total = n * k;
            }
        }
        if (total == 0 || length != total * 2 || count != total * 4) {
            return NO;
        }
        const float *values = (const float *)data;
        for (NSUInteger i = 0; i < total; i++) {
            out[i] = (__fp16)values[i];
        }
        return YES;
    }
    if ([dtype isEqualToString:@"BF16"]) {
        if (shape.count != 2) {
            return NO;
        }
        NSUInteger k = [shape[1] unsignedIntegerValue];
        if (n == 0 || k == 0 || n > 6912 || k > 3456) {
            return NO;
        }
        NSUInteger total = n * k;
        if (length != total * 2 || count != total * 2) {
            return NO;
        }
        const uint16_t *values = (const uint16_t *)data;
        for (NSUInteger i = 0; i < total; i++) {
            uint32_t bits = ((uint32_t)values[i]) << 16;
            float value;
            memcpy(&value, &bits, sizeof(value));
            out[i] = (__fp16)value;
        }
        return YES;
    }
    if (![dtype isEqualToString:@"Q8K128"] || shape.count != 2) {
        return NO;
    }
    NSUInteger k = [shape[1] unsignedIntegerValue];
    if (n > 6912 || k > 3456 || n == 0 || k == 0 || n % 16 || k % 128 ||
        length != n * k * 2 || count != (n / 16) * (k / 128) * 2176) {
        return NO;
    }
    NSUInteger groups = k / 128;
    for (NSUInteger row = 0; row < n; row++) {
        const uint8_t *tile = data + (row / 16) * groups * 2176;
        for (NSUInteger group = 0; group < groups; group++) {
            const uint8_t *block = tile + group * 2176;
            const int8_t *weights = (const int8_t *)block + (row % 16) * 4;
            float scale;
            memcpy(&scale, block + 2112 + (row % 16) * 4, sizeof(scale));
            __fp16 *values = out + row * k + group * 128;
            for (NSUInteger step = 0; step < 32; step++) {
                const int8_t *source = weights + step * 64;
                for (NSUInteger lane = 0; lane < 4; lane++) {
                    values[step * 4 + lane] = (__fp16)((float)source[lane] * scale);
                }
            }
        }
    }
    return YES;
}

static BOOL rebuildBlob(NSURL *output, NSDictionary *layout, NSData *model,
                        NSDictionary *index, NSString *prefix) {
    uint64_t length = [layout[@"length"] unsignedLongLongValue];
    if (length < 64 || length > 200 * 1024 * 1024) {
        return NO;
    }
    int fd = open(output.fileSystemRepresentation, O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd < 0) {
        return NO;
    }
    uint8_t *out = MAP_FAILED;
    if (ftruncate(fd, length) == 0) {
        out = mmap(NULL, length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    }
    close(fd);
    if (out == MAP_FAILED) {
        return NO;
    }
    BOOL ok = copyData(out, length, 0, layout[@"header"], 64);
    for (NSDictionary *record in layout[@"records"]) {
        if (!ok) break;
        uint64_t header = [record[@"offset"] unsignedLongLongValue];
        uint64_t start = [record[@"start"] unsignedLongLongValue];
        uint64_t size = [record[@"size"] unsignedLongLongValue];
        ok = validRange(start, size, length)
            && copyData(out, length, header, record[@"header"], 64);
        if (ok && record[@"tensor"]) {
            NSString *name = [NSString stringWithFormat:@"%@.%@", prefix, record[@"tensor"]];
            ok = start % 2 == 0 && writeTensor(model, index[name], out + start, size);
            if (!ok) fprintf(stderr, "Invalid HIMG tensor %s\n", name.UTF8String);
        } else if (ok) {
            ok = copyData(out, length, start, record[@"constant"], size);
        }
    }
    if (munmap(out, length) != 0) {
        return NO;
    }
    return ok;
}

static NSString *modelDigest(NSData *model) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const uint8_t *data = model.bytes;
    for (NSUInteger offset = 0; offset < model.length;) {
        CC_LONG count = (CC_LONG)MIN(model.length - offset, (NSUInteger)(8 * 1024 * 1024));
        CC_SHA256_Update(&ctx, data + offset, count);
        offset += count;
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    NSMutableString *result = [NSMutableString stringWithCapacity:64];
    for (NSUInteger i = 0; i < sizeof(digest); i++) {
        [result appendFormat:@"%02x", digest[i]];
    }
    return result;
}

static int failed(NSString *message, NSError *error) {
    fprintf(stderr, "%s%s%s\n", message.UTF8String, error ? ": " : "",
            error ? error.localizedDescription.UTF8String : "");
    return 1;
}

static id readJSON(NSURL *path, NSError **error) {
    NSData *data = [NSData dataWithContentsOfURL:path options:0 error:error];
    return data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:error] : nil;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 5) {
            fprintf(stderr, "usage: prepare-coreml TEMPLATES HIMG dit|dit_writing OUTPUT\n");
            return 2;
        }
        NSString *prefix = [NSString stringWithUTF8String:argv[3]];
        if (![prefix isEqualToString:@"dit"] && ![prefix isEqualToString:@"dit_writing"]) {
            return failed(@"Invalid model prefix", nil);
        }
        NSURL *templates = [NSURL fileURLWithFileSystemRepresentation:argv[1] isDirectory:YES relativeToURL:nil];
        NSURL *modelPath = [NSURL fileURLWithFileSystemRepresentation:argv[2] isDirectory:NO relativeToURL:nil];
        NSURL *output = [NSURL fileURLWithFileSystemRepresentation:argv[4] isDirectory:YES relativeToURL:nil];
        NSError *error = nil;
        NSDictionary *source = readJSON([templates URLByAppendingPathComponent:@"manifest.json"], &error);
        if (!source) {
            return failed(@"Read Core ML template manifest", error);
        }
        NSData *model = [NSData dataWithContentsOfURL:modelPath options:NSDataReadingMappedAlways error:&error];
        if (model.length < 16 || memcmp(model.bytes, "HIMG0001", 8)) {
            return failed(@"Open the HIMGv1 bundle", error);
        }
        uint64_t headerLength = readU64((const uint8_t *)model.bytes + 8);
        if (!validRange(16, headerLength, model.length)) {
            return failed(@"Invalid HIMG header length", nil);
        }
        NSData *json = [model subdataWithRange:NSMakeRange(16, headerLength)];
        NSDictionary *metadata = [NSJSONSerialization JSONObjectWithData:json options:0 error:&error];
        if (!metadata || [metadata[@"version"] intValue] != 1) {
            return failed(@"Read HIMG tensor directory", error);
        }
        NSMutableDictionary *index = [NSMutableDictionary dictionary];
        for (NSDictionary *tensor in metadata[@"tensors"]) {
            NSString *name = tensor[@"name"];
            if (!name || index[name]) {
                return failed(@"Invalid or duplicate HIMG tensor", nil);
            }
            index[name] = tensor;
        }
        NSFileManager *fm = NSFileManager.defaultManager;
        if (![fm createDirectoryAtURL:output withIntermediateDirectories:NO attributes:nil error:&error]) {
            return failed(@"Create compiled model directory", error);
        }
        for (NSDictionary *stage in source[@"stages"]) {
            @autoreleasepool {
                NSString *stem = [NSString stringWithFormat:@"stage-%02d", [stage[@"start"] intValue]];
                NSString *package = [stem stringByAppendingPathExtension:@"mlpackage"];
                NSURL *scratch = [output URLByAppendingPathComponent:package isDirectory:YES];
                if (![fm copyItemAtURL:[templates URLByAppendingPathComponent:package isDirectory:YES]
                                 toURL:scratch error:&error]) {
                    return failed(@"Copy Core ML package template", error);
                }
                NSDictionary *layout = readJSON(
                    [templates URLByAppendingPathComponent:[stem stringByAppendingPathExtension:@"json"]],
                    &error);
                NSURL *blob = [scratch URLByAppendingPathComponent:@"Data/com.apple.CoreML/weights/weight.bin"];
                if (![fm createDirectoryAtURL:blob.URLByDeletingLastPathComponent
                        withIntermediateDirectories:YES attributes:nil error:&error] ||
                    !layout || !rebuildBlob(blob, layout, model, index, prefix)) {
                    return failed(@"Build Core ML weight blob", error);
                }
                NSURL *compiled = [MLModel compileModelAtURL:scratch error:&error];
                NSURL *destination = [output URLByAppendingPathComponent:[stem stringByAppendingPathExtension:@"mlmodelc"]];
                if (!compiled || ![fm moveItemAtURL:compiled toURL:destination error:&error]) {
                    return failed(@"Compile Core ML stage", error);
                }
                if (![fm removeItemAtURL:scratch error:&error]) {
                    return failed(@"Release intermediate Core ML package", error);
                }
                printf("Compiled %s\n", stem.UTF8String);
                fflush(stdout);
            }
        }
        NSMutableDictionary *manifest = [source mutableCopy];
        manifest[@"prefix"] = prefix;
        manifest[@"sha256"] = modelDigest(model);
        NSData *payload = [NSJSONSerialization dataWithJSONObject:manifest options:NSJSONWritingPrettyPrinted error:&error];
        if (!payload || ![payload writeToURL:[output URLByAppendingPathComponent:@"manifest.json"]
                                     options:NSDataWritingAtomic error:&error]) {
            return failed(@"Write compiled model manifest", error);
        }
        return 0;
    }
}
