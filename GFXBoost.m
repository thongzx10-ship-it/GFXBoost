// GFXBoost: post-processing for Metal apps (color, contrast, sharpen, vignette).
// Tap with three fingers to toggle on/off and compare.
// Optional: a 256x16 lut.png (in the app's Documents or bundle) replaces the color grade.
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <objc/runtime.h>

// Effect settings are inside the shader: edit the numbers marked "TUNE".
static NSString *const kShader = @"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct V { float4 pos [[position]]; };\n"
"vertex V vs(uint i [[vertex_id]]) {\n"
"    float2 p = float2((i << 1) & 2, i & 2);\n"
"    V o; o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0); return o;\n"
"}\n"
"static float3 toSRGB(float3 c) {\n"
"    return select(1.055 * pow(c, float3(1.0 / 2.4)) - 0.055, c * 12.92, c <= 0.0031308);\n"
"}\n"
"static float3 toLinear(float3 c) {\n"
"    return select(pow((c + 0.055) / 1.055, float3(2.4)), c / 12.92, c <= 0.04045);\n"
"}\n"
"static float3 px(texture2d<float> t, int2 q, uint srgb) {\n"
"    q = clamp(q, int2(0), int2(int(t.get_width()) - 1, int(t.get_height()) - 1));\n"
"    float3 c = t.read(uint2(q)).rgb;\n"
"    return srgb ? toSRGB(c) : c;\n"
"}\n"
"static float3 applyLUT(texture2d<float> lut, float3 c) {\n"
"    constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
"    float b = c.b * 15.0, b0 = floor(b), b1 = min(b0 + 1.0, 15.0);\n"
"    float2 uv = float2((c.r * 15.0 + 0.5) / 256.0, (c.g * 15.0 + 0.5) / 16.0);\n"
"    float3 lo = lut.sample(s, uv + float2(b0 / 16.0, 0.0)).rgb;\n"
"    float3 hi = lut.sample(s, uv + float2(b1 / 16.0, 0.0)).rgb;\n"
"    return mix(lo, hi, float3(b - b0));\n"
"}\n"
"fragment float4 fs(V in [[stage_in]], texture2d<float> t [[texture(0)]],\n"
"                   texture2d<float> lut [[texture(1)]],\n"
"                   constant uint &srgb [[buffer(0)]],\n"
"                   constant uint &hasLut [[buffer(1)]]) {\n"
"    int2 p = int2(in.pos.xy);\n"
"    float3 c = px(t, p, srgb);\n"
"    float3 blur = (px(t, p + int2(1, 0), srgb) + px(t, p - int2(1, 0), srgb) +\n"
"                   px(t, p + int2(0, 1), srgb) + px(t, p - int2(0, 1), srgb)) * 0.25;\n"
"    c += clamp(c - blur, float3(-0.08), float3(0.08)) * 0.8;               // TUNE sharpen\n"
"    if (hasLut) {\n"
"        c = applyLUT(lut, saturate(c));\n"
"    } else {\n"
"        c *= 1.04;                                             // TUNE exposure\n"
"        c = (c - 0.5) * 1.10 + 0.5;                            // TUNE contrast\n"
"        float l = dot(c, float3(0.2126, 0.7152, 0.0722));\n"
"        c = mix(float3(l), c, float3(1.18));                   // TUNE saturation\n"
"        c *= float3(1.03, 1.00, 0.96);                         // TUNE warmth\n"
"    }\n"
"    float2 uv = in.pos.xy / float2(t.get_width(), t.get_height()) - 0.5;\n"
"    c *= 1.0 - dot(uv, uv) * 0.30;                         // TUNE vignette\n"
"    c = saturate(c);\n"
"    if (srgb) c = toLinear(c);\n"
"    return float4(c, t.read(uint2(p)).a);\n"
"}\n";

static BOOL gEnabled = YES;
static char kPendingKey;

static id<MTLRenderPipelineState> PipelineFor(id<MTLDevice> device, MTLPixelFormat format) {
    static NSMutableDictionary *cache;
    static id<MTLLibrary> library;
    @synchronized (kShader) {
        if (!cache) cache = [NSMutableDictionary new];
        id<MTLRenderPipelineState> state = cache[@(format)];
        if (state) return state;
        NSError *error = nil;
        if (!library) library = [device newLibraryWithSource:kShader options:nil error:&error];
        if (!library) { NSLog(@"[GFXBoost] shader error: %@", error); return nil; }
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [library newFunctionWithName:@"vs"];
        d.fragmentFunction = [library newFunctionWithName:@"fs"];
        d.colorAttachments[0].pixelFormat = format;
        state = [device newRenderPipelineStateWithDescriptor:d error:&error];
        if (!state) { NSLog(@"[GFXBoost] pipeline error: %@", error); return nil; }
        cache[@(format)] = state;
        return state;
    }
}

static id<MTLTexture> LoadLUT(id<MTLDevice> device) {
    static id<MTLTexture> lut;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *docs = NSSearchPathForDirectoriesInDomains(
            NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
        UIImage *image = [UIImage imageWithContentsOfFile:
            [docs stringByAppendingPathComponent:@"lut.png"]];
        if (!image) image = [UIImage imageWithContentsOfFile:
            [NSBundle.mainBundle.bundlePath stringByAppendingPathComponent:@"lut.png"]];
        CGImageRef cg = image.CGImage;
        if (!cg || CGImageGetWidth(cg) != 256 || CGImageGetHeight(cg) != 16) return;
        static uint8_t bytes[256 * 16 * 4];
        CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef ctx = CGBitmapContextCreate(bytes, 256, 16, 8, 256 * 4, space,
            (CGBitmapInfo)kCGImageAlphaPremultipliedLast);
        CGColorSpaceRelease(space);
        if (!ctx) return;
        CGContextDrawImage(ctx, CGRectMake(0, 0, 256, 16), cg);
        CGContextRelease(ctx);
        MTLTextureDescriptor *td = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
            width:256 height:16 mipmapped:NO];
        lut = [device newTextureWithDescriptor:td];
        [lut replaceRegion:MTLRegionMake2D(0, 0, 256, 16) mipmapLevel:0
                 withBytes:bytes bytesPerRow:256 * 4];
        NSLog(@"[GFXBoost] lut.png loaded");
    });
    return lut;
}

static void Apply(id<MTLCommandBuffer> cb, id<MTLTexture> target) {
    if (!gEnabled || !target || target.isFramebufferOnly || target.sampleCount > 1) return;
    MTLPixelFormat f = target.pixelFormat;
    BOOL srgb = (f == MTLPixelFormatBGRA8Unorm_sRGB || f == MTLPixelFormatRGBA8Unorm_sRGB);
    // HDR float formats are skipped on purpose.
    if (!srgb && f != MTLPixelFormatBGRA8Unorm && f != MTLPixelFormatRGBA8Unorm &&
        f != MTLPixelFormatRGB10A2Unorm && f != MTLPixelFormatBGR10A2Unorm) return;
    id<MTLRenderPipelineState> state = PipelineFor(cb.device, f);
    if (!state) return;

    static id<MTLTexture> copy;
    id<MTLTexture> source;
    @synchronized (kShader) {
        if (!copy || copy.width != target.width || copy.height != target.height ||
            copy.pixelFormat != f) {
            MTLTextureDescriptor *td = [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:f width:target.width
                height:target.height mipmapped:NO];
            td.usage = MTLTextureUsageShaderRead;
            td.storageMode = MTLStorageModePrivate;
            copy = [cb.device newTextureWithDescriptor:td];
        }
        source = copy;
    }
    if (!source) return;

    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromTexture:target sourceSlice:0 sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(target.width, target.height, 1)
                toTexture:source destinationSlice:0 destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];

    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
    uint32_t flag = srgb;
    id<MTLTexture> lut = LoadLUT(cb.device);
    uint32_t hasLut = lut != nil;
    [enc setRenderPipelineState:state];
    [enc setFragmentTexture:source atIndex:0];
    [enc setFragmentBytes:&flag length:sizeof(flag) atIndex:0];
    [enc setFragmentTexture:(lut ?: source) atIndex:1];
    [enc setFragmentBytes:&hasLut length:sizeof(hasLut) atIndex:1];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) { (void)source; }];
}

// ---- Hooks ----
static IMP Hook(Class cls, SEL sel, IMP replacement) {
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) return NULL;
    IMP original = method_getImplementation(m);
    if (!class_addMethod(cls, sel, replacement, method_getTypeEncoding(m)))
        method_setImplementation(class_getInstanceMethod(cls, sel), replacement);
    return original;
}

static void Remember(id cb, id drawable) {
    objc_setAssociatedObject(cb, &kPendingKey, drawable, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

static void (*oPresent)(id, SEL, id);
static void hPresent(id self, SEL _cmd, id drawable) {
    Remember(self, drawable);
    oPresent(self, _cmd, drawable);
}
static void (*oPresentAt)(id, SEL, id, CFTimeInterval);
static void hPresentAt(id self, SEL _cmd, id drawable, CFTimeInterval t) {
    Remember(self, drawable);
    oPresentAt(self, _cmd, drawable, t);
}
static void (*oPresentAfter)(id, SEL, id, CFTimeInterval);
static void hPresentAfter(id self, SEL _cmd, id drawable, CFTimeInterval t) {
    Remember(self, drawable);
    oPresentAfter(self, _cmd, drawable, t);
}
// All of the app's encoders have ended by commit time, so encode here.
static void (*oCommit)(id, SEL);
static void hCommit(id self, SEL _cmd) {
    id<CAMetalDrawable> drawable = objc_getAssociatedObject(self, &kPendingKey);
    if (drawable) {
        Remember(self, nil);
        Apply(self, drawable.texture);
    }
    oCommit(self, _cmd);
}

static id (*oNextDrawable)(id, SEL);
static void (*oSetFBOnly)(id, SEL, BOOL);
static id hNextDrawable(id self, SEL _cmd) {
    if (oSetFBOnly) oSetFBOnly(self, @selector(setFramebufferOnly:), NO);
    return oNextDrawable(self, _cmd);
}
static void hSetFBOnly(id self, SEL _cmd, BOOL value) {
    oSetFBOnly(self, _cmd, NO);
}

// ---- Three-finger tap ----
@interface GFXToggle : NSObject <UIGestureRecognizerDelegate>
@end
@implementation GFXToggle
- (void)tap { gEnabled = !gEnabled; }
- (BOOL)gestureRecognizer:(UIGestureRecognizer *)a
    shouldRecognizeSimultaneouslyWithGestureRecognizer:(UIGestureRecognizer *)b { return YES; }
@end

static void AddGesture(void) {
    static GFXToggle *toggle;
    static __weak UIWindow *attached;
    UIWindow *window = nil;
    for (UIScene *scene in UIApplication.sharedApplication.connectedScenes) {
        if (![scene isKindOfClass:UIWindowScene.class]) continue;
        for (UIWindow *w in ((UIWindowScene *)scene).windows)
            if (w.isKeyWindow) window = w;
    }
    if (window && window != attached) {
        if (!toggle) toggle = [GFXToggle new];
        UITapGestureRecognizer *g = [[UITapGestureRecognizer alloc]
            initWithTarget:toggle action:@selector(tap)];
        g.numberOfTouchesRequired = 3;
        g.cancelsTouchesInView = NO;
        g.delaysTouchesEnded = NO;
        g.delegate = toggle;
        [window addGestureRecognizer:g];
        attached = window;
    }
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC),
                   dispatch_get_main_queue(), ^{ AddGesture(); });
}

__attribute__((constructor)) static void GFXInit(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandBuffer> probe = [[device newCommandQueue] commandBuffer];
        if (!probe) return;
        Class cb = object_getClass(probe);
        oPresent = (void *)Hook(cb, @selector(presentDrawable:), (IMP)hPresent);
        oPresentAt = (void *)Hook(cb, @selector(presentDrawable:atTime:), (IMP)hPresentAt);
        oPresentAfter = (void *)Hook(cb, @selector(presentDrawable:afterMinimumDuration:), (IMP)hPresentAfter);
        oCommit = (void *)Hook(cb, @selector(commit), (IMP)hCommit);
        [probe commit];
        oSetFBOnly = (void *)Hook(CAMetalLayer.class, @selector(setFramebufferOnly:), (IMP)hSetFBOnly);
        oNextDrawable = (void *)Hook(CAMetalLayer.class, @selector(nextDrawable), (IMP)hNextDrawable);
        NSLog(@"[GFXBoost] loaded");
        dispatch_async(dispatch_get_main_queue(), ^{ AddGesture(); });
    }
}
