#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <CommonCrypto/CommonDigest.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// Rust links without Clang's availability runtime. The Core ML API calls are
// guarded by the explicit macOS version check in haidass_ml_open.
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

static void write_error(char *message, size_t capacity, NSString *detail) {
    snprintf(message, capacity, "%s", detail.UTF8String ?: "Unknown Core ML error");
}

static NSArray<NSNumber *> *contiguous_strides(NSArray<NSNumber *> *shape) {
    NSMutableArray<NSNumber *> *strides = [NSMutableArray arrayWithCapacity:shape.count];
    NSInteger stride = 1;
    for (NSNumber *dimension in shape.reverseObjectEnumerator) {
        [strides insertObject:@(stride) atIndex:0];
        stride *= dimension.integerValue;
    }
    return strides;
}

@interface HaidassStage : NSObject
@property(nonatomic, strong) MLModel *model;
@property(nonatomic, copy) NSArray<NSString *> *names;
@property(nonatomic, copy) NSArray<NSArray<NSNumber *> *> *shapes;
@property(nonatomic, copy) NSArray<NSArray<NSNumber *> *> *strides;
@end

@implementation HaidassStage
@end

void *haidass_ml_open(const char *path, bool cpu_only, size_t tokens, size_t prefix,
                     size_t layers, char *message, size_t capacity) {
    @autoreleasepool {
        if (NSProcessInfo.processInfo.operatingSystemVersion.majorVersion >= 15) {
            NSURL *url = [NSURL fileURLWithFileSystemRepresentation:path
                                                        isDirectory:YES relativeToURL:nil];
            MLModelConfiguration *config = [MLModelConfiguration new];
            config.computeUnits = cpu_only ? MLComputeUnitsCPUOnly : MLComputeUnitsCPUAndNeuralEngine;
            NSError *error = nil;
            MLModel *model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
            if (!model) {
                write_error(message, capacity, error.localizedDescription);
                return NULL;
            }

            NSArray *names = @[@"x", @"modulation", @"cos", @"sin", @"prefix_k", @"prefix_v", @"mask"];
            NSArray *x = @[@2, @(tokens), @1152];
            NSArray *rope = @[@2, @1, @(tokens), @128];
            NSArray *kv = @[@(layers), @2, @9, @(prefix), @128];
            NSArray *shapes = @[x, @[@4, @1152], rope, rope, kv, kv,
                                @[@2, @1, @1, @(prefix + tokens)]];
            NSDictionary *inputs = model.modelDescription.inputDescriptionsByName;
            NSDictionary *outputs = model.modelDescription.outputDescriptionsByName;
            if (inputs.count != names.count || outputs.count != 1) {
                write_error(message, capacity, @"Unexpected DiT stage input or output count");
                return NULL;
            }
            for (NSUInteger index = 0; index <= names.count; index++) {
                BOOL is_output = index == names.count;
                NSString *name = is_output ? @"x_out" : names[index];
                NSArray *shape = is_output ? x : shapes[index];
                MLFeatureDescription *feature = (is_output ? outputs : inputs)[name];
                MLMultiArrayConstraint *constraint = feature.multiArrayConstraint;
                if (constraint.dataType != MLMultiArrayDataTypeFloat16
                        || ![constraint.shape isEqualToArray:shape]) {
                    write_error(message, capacity,
                                [NSString stringWithFormat:@"Invalid DiT stage tensor %@", name]);
                    return NULL;
                }
            }

            HaidassStage *stage = [HaidassStage new];
            stage.model = model;
            stage.names = names;
            stage.shapes = shapes;
            NSMutableArray *strides = [NSMutableArray arrayWithCapacity:shapes.count];
            for (NSArray *shape in shapes) {
                [strides addObject:contiguous_strides(shape)];
            }
            stage.strides = strides;
            return (__bridge_retained void *)stage;
        }
        write_error(message, capacity, @"Core ML DiT requires macOS 15 or newer");
        return NULL;
    }
}

void haidass_ml_close(void *handle) {
    @autoreleasepool {
        (void)CFBridgingRelease(handle);
    }
}

bool haidass_ml_run(void *handle, const uint16_t *const *inputs, uint16_t *output,
                    char *message, size_t capacity) API_AVAILABLE(macos(15.0)) {
    @autoreleasepool {
        HaidassStage *stage = (__bridge HaidassStage *)handle;
        NSError *error = nil;
        NSMutableDictionary *features = [NSMutableDictionary dictionaryWithCapacity:stage.names.count];
        for (NSUInteger i = 0; i < stage.names.count; i++) {
            MLMultiArray *array = [[MLMultiArray alloc] initWithDataPointer:(void *)inputs[i]
                shape:stage.shapes[i] dataType:MLMultiArrayDataTypeFloat16
                strides:stage.strides[i] deallocator:nil error:&error];
            if (!array) {
                write_error(message, capacity, error.localizedDescription);
                return false;
            }
            features[stage.names[i]] = [MLFeatureValue featureValueWithMultiArray:array];
        }
        MLDictionaryFeatureProvider *provider =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:features error:&error];
        if (!provider) {
            write_error(message, capacity, error.localizedDescription);
            return false;
        }
        id<MLFeatureProvider> prediction = [stage.model predictionFromFeatures:provider error:&error];
        MLMultiArray *values = [prediction featureValueForName:@"x_out"].multiArrayValue;
        if (values.dataType != MLMultiArrayDataTypeFloat16
                || ![values.shape isEqualToArray:stage.shapes[0]]) {
            write_error(message, capacity, error.localizedDescription ?: @"Invalid DiT stage output");
            return false;
        }

        __block bool copied = false;
        [values getBytesWithHandler:^(const void *bytes, NSInteger size) {
            if (!bytes || size < (NSInteger)(values.count * sizeof(uint16_t))) {
                return;
            }
            if ([values.strides isEqualToArray:stage.strides[0]]) {
                memcpy(output, bytes, values.count * sizeof(uint16_t));
                copied = true;
                return;
            }
            const uint16_t *source = bytes;
            NSInteger index = 0;
            NSInteger b_stride = values.strides[0].integerValue;
            NSInteger t_stride = values.strides[1].integerValue;
            NSInteger c_stride = values.strides[2].integerValue;
            NSInteger batch = values.shape[0].integerValue;
            NSInteger tokens = values.shape[1].integerValue;
            NSInteger channels = values.shape[2].integerValue;
            NSInteger last = (batch - 1) * b_stride + (tokens - 1) * t_stride + (channels - 1) * c_stride;
            if (b_stride < 0 || t_stride < 0 || c_stride < 0 || last >= size / (NSInteger)sizeof(uint16_t)) {
                return;
            }
            for (NSInteger b = 0; b < batch; b++) {
                for (NSInteger t = 0; t < tokens; t++) {
                    for (NSInteger c = 0; c < channels; c++) {
                        output[index++] = source[b * b_stride + t * t_stride + c * c_stride];
                    }
                }
            }
            copied = true;
        }];
        if (!copied) {
            write_error(message, capacity, @"Core ML returned an invalid output buffer");
        }
        return copied;
    }
}

void haidass_ml_hash(const uint8_t *bytes, size_t length, uint8_t *digest) {
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    while (length > 0) {
        CC_LONG chunk = (CC_LONG)MIN(length, (size_t)(1024 * 1024));
        CC_SHA256_Update(&context, bytes, chunk);
        bytes += chunk;
        length -= chunk;
    }
    CC_SHA256_Final(digest, &context);
}
