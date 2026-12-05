#include <android/asset_manager_jni.h>
#include <android/hardware_buffer_jni.h>
#include <android/native_window_jni.h>
#include <jni.h>
#include <dlfcn.h>
#include <cstdint>

#include <memory>
#include <mutex>
#include <string>

#include "pipeline.h"

namespace {

std::mutex gErrMu;
std::string gCreateErr;

ff::Pipeline* P(jlong h) { return reinterpret_cast<ff::Pipeline*>(h); }

}  // namespace

#define FN(ret, name) extern "C" JNIEXPORT ret JNICALL Java_com_fluidframes_vulkan_NativeBridge_##name

FN(jlong, nativeCreate)(JNIEnv* env, jclass, jobject assetManager) {
    AAssetManager* am = AAssetManager_fromJava(env, assetManager);
    std::string err;
    auto p = ff::Pipeline::Create(am, &err);
    if (!p) {
        std::lock_guard<std::mutex> l(gErrMu);
        gCreateErr = err;
        return 0;
    }
    return reinterpret_cast<jlong>(p.release());
}

// Đặt chế độ hiệu năng/điện của NPU Samsung (ENN): 0 LOW_POWER, 4 BALANCED, 7 PERFORMANCE.
// LiteRT dispatch tự ép PERFORMANCE cho Exynos 2600 (9965); gọi lại sau khi nạp model để hạ xung.
FN(jstring, nativeEnnPerf)(JNIEnv* env, jclass, jint mode) {
    void* lib = dlopen("libenn_public_api_cpp.so", RTLD_NOW);
    if (!lib) { std::string m = std::string("không mở được libenn: ") + (dlerror() ? dlerror() : ""); return env->NewStringUTF(m.c_str()); }
    using Fn = int (*)(uint32_t);
    auto fn = reinterpret_cast<Fn>(dlsym(lib, "EnnSetPreferencePerfMode"));
    if (!fn) return env->NewStringUTF("không có EnnSetPreferencePerfMode");
    int ret = fn(static_cast<uint32_t>(mode));
    std::string m = "mode=" + std::to_string(mode) + " ret=" + std::to_string(ret);
    return env->NewStringUTF(m.c_str());
}

FN(jstring, nativeCreateError)(JNIEnv* env, jclass) {
    std::lock_guard<std::mutex> l(gErrMu);
    return env->NewStringUTF(gCreateErr.c_str());
}

FN(void, nativeDestroy)(JNIEnv*, jclass, jlong h) { delete P(h); }

FN(jboolean, nativeSetSurface)(JNIEnv* env, jclass, jlong h, jobject surface) {
    ANativeWindow* w = surface ? ANativeWindow_fromSurface(env, surface) : nullptr;
    // Pipeline nhận quyền sở hữu 1 tham chiếu và tự release.
    return P(h)->SetSurface(w) ? JNI_TRUE : JNI_FALSE;
}

FN(jboolean, nativeConfigure)(JNIEnv*, jclass, jlong h, jint w, jint hh) {
    return P(h)->Configure(w, hh) ? JNI_TRUE : JNI_FALSE;
}

FN(void, nativeSetTune)(JNIEnv*, jclass, jlong h, jfloat st, jfloat oc, jint flags) {
    P(h)->SetTune(st, oc, flags);
}

FN(jint, nativeBegin)(JNIEnv* env, jclass, jlong h, jobject prev, jobject cur, jboolean nn, jboolean bm) {
    AHardwareBuffer* a = AHardwareBuffer_fromHardwareBuffer(env, prev);
    AHardwareBuffer* b = AHardwareBuffer_fromHardwareBuffer(env, cur);
    if (!a || !b) return ff::kBeginError;
    return P(h)->Begin(a, b, nn == JNI_TRUE, bm == JNI_TRUE);
}

FN(jobject, nativeNnInput)(JNIEnv* env, jclass, jlong h) {
    size_t n = 0;
    float* p = P(h)->NnInput(&n);
    return p ? env->NewDirectByteBuffer(p, static_cast<jlong>(n)) : nullptr;
}

FN(jobject, nativeNnFlow)(JNIEnv* env, jclass, jlong h) {
    size_t n = 0;
    float* p = P(h)->NnFlow(&n);
    return p ? env->NewDirectByteBuffer(p, static_cast<jlong>(n)) : nullptr;
}

FN(jint, nativeNnPre)(JNIEnv* env, jclass, jlong h, jobject prev, jobject cur) {
    AHardwareBuffer* a = AHardwareBuffer_fromHardwareBuffer(env, prev);
    AHardwareBuffer* b = AHardwareBuffer_fromHardwareBuffer(env, cur);
    if (!a || !b) return -1;
    return P(h)->NnPre(a, b);
}

FN(jboolean, nativeNnWait)(JNIEnv*, jclass, jlong h, jint slot) {
    return P(h)->NnWait(slot) ? JNI_TRUE : JNI_FALSE;
}

FN(jobject, nativeNnInputOf)(JNIEnv* env, jclass, jlong h, jint slot) {
    size_t n = 0;
    float* p = P(h)->NnInputOf(slot, &n);
    return p ? env->NewDirectByteBuffer(p, static_cast<jlong>(n)) : nullptr;
}

FN(jobject, nativeNnFlowOf)(JNIEnv* env, jclass, jlong h, jint slot) {
    size_t n = 0;
    float* p = P(h)->NnFlowOf(slot, &n);
    return p ? env->NewDirectByteBuffer(p, static_cast<jlong>(n)) : nullptr;
}

FN(jlong, nativeNnPost)(JNIEnv*, jclass, jlong h, jint slot) {
    return static_cast<jlong>(P(h)->NnPost(slot));
}

FN(jlong, nativeGpuAsync)(JNIEnv* env, jclass, jlong h, jobject prev, jobject cur) {
    AHardwareBuffer* a = AHardwareBuffer_fromHardwareBuffer(env, prev);
    AHardwareBuffer* b = AHardwareBuffer_fromHardwareBuffer(env, cur);
    if (!a || !b) return -1;
    return static_cast<jlong>(P(h)->GpuAsync(a, b));
}

FN(jlong, nativeDoneSeq)(JNIEnv*, jclass, jlong h) {
    return static_cast<jlong>(P(h)->DoneSeq());
}

FN(jboolean, nativeFinish)(JNIEnv*, jclass, jlong h, jboolean interp, jboolean nnFlowReady, jfloat gapMs) {
    return P(h)->Finish(interp == JNI_TRUE, nnFlowReady == JNI_TRUE, gapMs) ? JNI_TRUE : JNI_FALSE;
}

FN(jboolean, nativePresentReal)(JNIEnv* env, jclass, jlong h, jobject cur) {
    AHardwareBuffer* b = AHardwareBuffer_fromHardwareBuffer(env, cur);
    if (!b) return JNI_FALSE;
    return P(h)->PresentReal(b) ? JNI_TRUE : JNI_FALSE;
}

FN(void, nativeStats)(JNIEnv* env, jclass, jlong h, jfloatArray out) {
    float tmp[16] = {};
    P(h)->GetStats(tmp, 16);
    const jsize n = env->GetArrayLength(out);
    env->SetFloatArrayRegion(out, 0, n < 16 ? n : 16, tmp);
}

FN(jstring, nativeLastError)(JNIEnv* env, jclass, jlong h) {
    return env->NewStringUTF(P(h)->LastError().c_str());
}

FN(jboolean, nativeSrInit)(JNIEnv* env, jclass, jlong h, jobject assetManager, jint mw, jint mh, jint scale, jint srcW, jint srcH,
                           jint cropX, jint cropY, jfloat inScale, jint inZp, jfloat outScale, jint outZp, jint margin, jint ramp) {
    AAssetManager* am = AAssetManager_fromJava(env, assetManager);
    return P(h)->SrInit(am, mw, mh, scale, srcW, srcH, cropX, cropY, inScale, inZp, outScale, outZp, margin, ramp) ? JNI_TRUE : JNI_FALSE;
}

FN(jobject, nativeSrIn)(JNIEnv* env, jclass, jlong h) {
    size_t n = 0;
    uint8_t* p = P(h)->SrIn(&n);
    return p ? env->NewDirectByteBuffer(p, static_cast<jlong>(n)) : nullptr;
}

FN(jobject, nativeSrOut)(JNIEnv* env, jclass, jlong h) {
    size_t n = 0;
    uint8_t* p = P(h)->SrOut(&n);
    return p ? env->NewDirectByteBuffer(p, static_cast<jlong>(n)) : nullptr;
}

FN(jboolean, nativeSrPre)(JNIEnv* env, jclass, jlong h, jobject lr) {
    AHardwareBuffer* a = AHardwareBuffer_fromHardwareBuffer(env, lr);
    return (a && P(h)->SrPre(a)) ? JNI_TRUE : JNI_FALSE;
}

FN(jboolean, nativeSrPost)(JNIEnv* env, jclass, jlong h, jobject lr, jobject token, jint slot) {
    AHardwareBuffer* a = AHardwareBuffer_fromHardwareBuffer(env, lr);
    AHardwareBuffer* t = AHardwareBuffer_fromHardwareBuffer(env, token);
    return (a && t && P(h)->SrPost(a, t, slot)) ? JNI_TRUE : JNI_FALSE;
}

// Bench warp Vulkan trên một Pipeline tạm (không đụng pipeline đang chạy).
FN(jstring, nativeBenchWarp)(JNIEnv* env, jclass, jobject assetManager, jint outW, jint outH, jint procW, jint procH, jint iters) {
    AAssetManager* am = AAssetManager_fromJava(env, assetManager);
    std::string err;
    auto p = ff::Pipeline::Create(am, &err);
    if (!p) return env->NewStringUTF(("Vulkan warp: không tạo được pipeline: " + err).c_str());
    std::string r = p->BenchWarp(outW, outH, procW, procH, iters);
    return env->NewStringUTF(r.c_str());
}

// Stress A/B Vulkan: mở một Pipeline riêng, chạy khung liên tục theo từng đợt (Kotlin xen kẽ với OpenCL).
FN(jlong, nativeStressOpen)(JNIEnv* env, jclass, jobject assetManager, jint outW, jint outH, jint procW, jint procH, jint prio) {
    AAssetManager* am = AAssetManager_fromJava(env, assetManager);
    std::string err;
    ff::Pipeline::SetRequestedPriority(prio);
    auto p = ff::Pipeline::Create(am, &err);
    ff::Pipeline::SetRequestedPriority(0);
    if (!p) { std::lock_guard<std::mutex> l(gErrMu); gCreateErr = err; return 0; }
    if (!p->StressOpen(outW, outH, procW, procH)) {
        std::lock_guard<std::mutex> l(gErrMu); gCreateErr = "StressOpen: " + p->LastError(); return 0;
    }
    return reinterpret_cast<jlong>(p.release());
}

FN(jdoubleArray, nativeStressRun)(JNIEnv* env, jclass, jlong h, jint frames) {
    auto* p = reinterpret_cast<ff::Pipeline*>(h);
    if (!p || frames <= 0) return nullptr;
    std::vector<double> out(static_cast<size_t>(frames) * 2);
    if (!p->StressRun(frames, out.data())) return nullptr;
    jdoubleArray arr = env->NewDoubleArray(frames * 2);
    if (arr) env->SetDoubleArrayRegion(arr, 0, frames * 2, out.data());
    return arr;
}

FN(jstring, nativeStressPrio)(JNIEnv* env, jclass, jlong h) {
    auto* p = reinterpret_cast<ff::Pipeline*>(h);
    return env->NewStringUTF(p ? p->PriorityInfo().c_str() : "");
}

FN(void, nativeStressClose)(JNIEnv*, jclass, jlong h) {
    auto* p = reinterpret_cast<ff::Pipeline*>(h);
    if (!p) return;
    p->StressClose();
    delete p;
}

// Chế độ tính toán OpenCL (thử nghiệm) cho đường NPU.
FN(jstring, nativeSetClMode)(JNIEnv* env, jclass, jlong h, jboolean on) {
    auto* p = reinterpret_cast<ff::Pipeline*>(h);
    if (!p) return env->NewStringUTF("");
    return env->NewStringUTF(p->SetClMode(on == JNI_TRUE).c_str());
}

FN(jstring, nativeClInfo)(JNIEnv* env, jclass, jlong h) {
    auto* p = reinterpret_cast<ff::Pipeline*>(h);
    return env->NewStringUTF(p ? p->ClInfo().c_str() : "");
}

// Tensor NN đầu vào INT8 (model *_i8io).
FN(jboolean, nativeSetNnInt8)(JNIEnv*, jclass, jlong h, jboolean on) {
    auto* p = reinterpret_cast<ff::Pipeline*>(h);
    return (p && p->SetNnInt8(on == JNI_TRUE)) ? JNI_TRUE : JNI_FALSE;
}
