#include "pipeline.h"
#include "cl/cl_engine.h"
#include <unistd.h>

#include <android/log.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstring>

#define TAG "ff-native"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

// Chỉ dùng trong hàm trả về bool của Pipeline.
#define VK_TRY(expr)                                   \
    do {                                               \
        VkResult r_ = (expr);                          \
        if (r_ != VK_SUCCESS) return Fail(#expr, r_);  \
    } while (0)

namespace ff {
namespace {

using Clock = std::chrono::steady_clock;

double MsSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

constexpr int kBlock = 8;                        // phải khớp blockmatch.comp
constexpr float kSceneCutDiff = 0.28f;           // mean |luma diff| (0..1) coi là chuyển cảnh
constexpr float kLargeMotionFrac = 0.35f;        // tỉ lệ block chạm biên vùng tìm kiếm
constexpr size_t kMaxAhbCache = 16;
constexpr uint64_t kAcquireTimeoutNs = 100000000ull;
constexpr int kBindingCount = 12;

uint32_t CeilDiv(int a, int b) { return static_cast<uint32_t>((a + b - 1) / b); }
std::atomic<int> gRequestedPriority{0};

}  // namespace

// ---------------------------------------------------------------------------------------------
// Vòng đời
// ---------------------------------------------------------------------------------------------

void Pipeline::SetRequestedPriority(int p) { gRequestedPriority.store(p); }

std::unique_ptr<Pipeline> Pipeline::Create(AAssetManager* assets, std::string* err) {
    std::unique_ptr<Pipeline> p(new Pipeline());
    if (!p->Init(assets)) {
        if (err) *err = p->LastError();
        return nullptr;
    }
    return p;
}

Pipeline::~Pipeline() {
    if (dev_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(dev_);
        cl_.reset();   // nhả các import dma_buf của OpenCL trước khi huỷ bộ nhớ Vulkan
        for (int i = 0; i < kAsync; ++i) { DestroyExtBuf(clPrev_[i]); DestroyExtBuf(clCur_[i]); DestroyExtBuf(clOut_[i]); }
        if (pPack_) vkDestroyPipeline(dev_, pPack_, nullptr);
        DestroyImg(stressImg_[0]); DestroyImg(stressImg_[1]);
        DestroySwapchain();
        if (surface_ != VK_NULL_HANDLE) vkDestroySurfaceKHR(inst_, surface_, nullptr);
        DestroyAhbCache();
        for (auto& f : af_) {
            DestroyImg(f.lowPrev); DestroyImg(f.lowCur); DestroyImg(f.flow); DestroyImg(f.out);
            DestroyBuf(f.metrics); DestroyBuf(f.nnIn); DestroyBuf(f.nnFlow); DestroyImg(f.aux);
            if (f.fencePre) vkDestroyFence(dev_, f.fencePre, nullptr);
            if (f.fence) vkDestroyFence(dev_, f.fence, nullptr);
            if (f.qp) vkDestroyQueryPool(dev_, f.qp, nullptr);
            if (f.acqA) vkDestroySemaphore(dev_, f.acqA, nullptr);
            if (f.acqB) vkDestroySemaphore(dev_, f.acqB, nullptr);
        }
        DestroyImg(lowPrev_);
        DestroyImg(lowCur_);
        DestroyImg(flow_);
        DestroyImg(aux_);
        DestroyImg(out_);
        DestroyBuf(nnIn_);
        DestroyBuf(nnFlow_);
        DestroyBuf(metrics_);
        vkDestroyPipeline(dev_, pPre_, nullptr);
        if (pNnPack_) vkDestroyPipeline(dev_, pNnPack_, nullptr);
        vkDestroyPipeline(dev_, pBlock_, nullptr);
        vkDestroyPipeline(dev_, pFlowPack_, nullptr);
        vkDestroyPipeline(dev_, pWarp_, nullptr);
        if (pSrPre_) vkDestroyPipeline(dev_, pSrPre_, nullptr);
        if (pSrPost_) vkDestroyPipeline(dev_, pSrPost_, nullptr);
        if (fenceSr_) vkDestroyFence(dev_, fenceSr_, nullptr);
        DestroyBuf(srIn_);
        DestroyBuf(srOut_);
        for (auto& im : srHr_) DestroyImg(im);
        vkDestroyDescriptorPool(dev_, dpool_, nullptr);
        vkDestroyPipelineLayout(dev_, pl_, nullptr);
        vkDestroyDescriptorSetLayout(dev_, dsl_, nullptr);
        vkDestroySampler(dev_, sampler_, nullptr);
        vkDestroyQueryPool(dev_, qp_, nullptr);
        vkDestroyFence(dev_, fenceA_, nullptr);
        vkDestroyFence(dev_, fenceB_, nullptr);
        vkDestroySemaphore(dev_, acquireSem_, nullptr);
        if (acquireSem2_) vkDestroySemaphore(dev_, acquireSem2_, nullptr);
        vkDestroyCommandPool(dev_, pool_, nullptr);
        vkDestroyDevice(dev_, nullptr);
    }
    if (window_) ANativeWindow_release(window_);
    if (inst_ != VK_NULL_HANDLE) vkDestroyInstance(inst_, nullptr);
}

bool Pipeline::Fail(const char* what, VkResult r) {
    char buf[256];
    snprintf(buf, sizeof(buf), "%s -> VkResult %d", what, static_cast<int>(r));
    return FailMsg(buf);
}

bool Pipeline::FailMsg(const std::string& msg) {
    LOGE("%s", msg.c_str());
    std::lock_guard<std::mutex> l(errMu_);
    err_ = msg;
    return false;
}

std::string Pipeline::LastError() {
    std::lock_guard<std::mutex> l(errMu_);
    return err_;
}

bool Pipeline::Init(AAssetManager* assets) {
    assets_ = assets;
    // Instance (Vulkan 1.1)
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "fluidframes";
    ai.apiVersion = VK_API_VERSION_1_1;
    const char* instExts[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_ANDROID_SURFACE_EXTENSION_NAME};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = instExts;
    VK_TRY(vkCreateInstance(&ici, nullptr, &inst_));

    uint32_t n = 0;
    VK_TRY(vkEnumeratePhysicalDevices(inst_, &n, nullptr));
    if (n == 0) return FailMsg("Không có thiết bị Vulkan");
    std::vector<VkPhysicalDevice> pds(n);
    VK_TRY(vkEnumeratePhysicalDevices(inst_, &n, pds.data()));
    pd_ = pds[0];

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(pd_, &props);
    LOGI("GPU: %s, Vulkan %u.%u", props.deviceName, VK_VERSION_MAJOR(props.apiVersion),
         VK_VERSION_MINOR(props.apiVersion));
    if (props.apiVersion < VK_API_VERSION_1_1) return FailMsg("Cần Vulkan >= 1.1");
    tsPeriod_ = props.limits.timestampPeriod;
    vkGetPhysicalDeviceMemoryProperties(pd_, &memProps_);

    // Queue family có graphics + compute
    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd_, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(pd_, &qn, qprops.data());
    bool found = false;
    for (uint32_t i = 0; i < qn; ++i) {
        const VkQueueFlags want = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        if ((qprops[i].queueFlags & want) == want) {
            qf_ = i;
            found = true;
            const uint32_t bits = qprops[i].timestampValidBits;
            tsValid_ = bits > 0 && props.limits.timestampComputeAndGraphics;
            tsMask_ = bits >= 64 ? ~0ull : ((1ull << bits) - 1ull);
            break;
        }
    }
    if (!found) return FailMsg("Không có queue graphics+compute");

    // Extension thiết bị bắt buộc
    const char* devExts[] = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME,
        VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME,
    };
    uint32_t en = 0;
    vkEnumerateDeviceExtensionProperties(pd_, nullptr, &en, nullptr);
    std::vector<VkExtensionProperties> eprops(en);
    vkEnumerateDeviceExtensionProperties(pd_, nullptr, &en, eprops.data());
    for (const char* want : devExts) {
        bool ok = false;
        for (const auto& e : eprops) {
            if (strcmp(e.extensionName, want) == 0) { ok = true; break; }
        }
        if (!ok) return FailMsg(std::string("Thiếu extension: ") + want);
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qf_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    std::vector<const char*> exts(devExts, devExts + sizeof(devExts) / sizeof(devExts[0]));
    // Xuất bộ nhớ dạng dma_buf cho chế độ OpenCL (không bắt buộc).
    {
        bool fdExt = false, dmaExt = false;
        for (const auto& e : eprops) {
            if (strcmp(e.extensionName, "VK_KHR_external_memory_fd") == 0) fdExt = true;
            if (strcmp(e.extensionName, "VK_EXT_external_memory_dma_buf") == 0) dmaExt = true;
        }
        if (fdExt && dmaExt) {
            exts.push_back("VK_KHR_external_memory_fd");
            exts.push_back("VK_EXT_external_memory_dma_buf");
            dmaBufExport_ = true;
        }
    }
    dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
    dci.ppEnabledExtensionNames = exts.data();

    // Ưu tiên hàng đợi (VK_KHR/EXT_global_priority): tự khai struct để không phụ thuộc phiên bản header NDK.
    struct GlobalPrioInfo { VkStructureType sType; const void* pNext; int32_t globalPriority; };
    GlobalPrioInfo gp{static_cast<VkStructureType>(1000174000), nullptr, 0};
    const int want = gRequestedPriority.load();
    if (want > 0) {
        const char* prioExt = nullptr;
        for (const auto& e : eprops) {
            if (strcmp(e.extensionName, "VK_KHR_global_priority") == 0) { prioExt = "VK_KHR_global_priority"; break; }
            if (strcmp(e.extensionName, "VK_EXT_global_priority") == 0) prioExt = "VK_EXT_global_priority";
        }
        if (!prioExt) {
            prioInfo_ = "driver không có global_priority";
        } else {
            gp.globalPriority = want >= 2 ? 1024 : 512;   // REALTIME : HIGH
            qci.pNext = &gp;
            exts.push_back(prioExt);
            dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
            dci.ppEnabledExtensionNames = exts.data();
            VkResult r = vkCreateDevice(pd_, &dci, nullptr, &dev_);
            if (r == VK_SUCCESS) {
                prioInfo_ = std::string(want >= 2 ? "REALTIME" : "HIGH") + " qua " + prioExt + " (được cấp)";
            } else {
                prioInfo_ = std::string("xin ") + (want >= 2 ? "REALTIME" : "HIGH") + " bị từ chối (VkResult " + std::to_string(r) + ")";
                dev_ = VK_NULL_HANDLE;
                qci.pNext = nullptr;
                exts.pop_back();
                dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
            }
        }
    }
    if (dev_ == VK_NULL_HANDLE) VK_TRY(vkCreateDevice(pd_, &dci, nullptr, &dev_));
    if (dmaBufExport_) {
        pfnGetMemoryFd_ = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(dev_, "vkGetMemoryFdKHR"));
        if (!pfnGetMemoryFd_) dmaBufExport_ = false;
    }
    vkGetDeviceQueue(dev_, qf_, 0, &queue_);

    pfnGetAhbProps_ = reinterpret_cast<PFN_vkGetAndroidHardwareBufferPropertiesANDROID>(
        vkGetDeviceProcAddr(dev_, "vkGetAndroidHardwareBufferPropertiesANDROID"));
    if (!pfnGetAhbProps_) return FailMsg("Không lấy được vkGetAndroidHardwareBufferPropertiesANDROID");

    // Command pool + buffer
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = qf_;
    VK_TRY(vkCreateCommandPool(dev_, &cpi, nullptr, &pool_));
    VkCommandBuffer cbs[4];
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool_;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 4;
    VK_TRY(vkAllocateCommandBuffers(dev_, &cai, cbs));
    cmdInit_ = cbs[0];
    cmdPre_ = cbs[1];
    cmdWarp_ = cbs[2];
    cmdBlit_ = cbs[3];

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_TRY(vkCreateFence(dev_, &fci, nullptr, &fenceA_));
    VK_TRY(vkCreateFence(dev_, &fci, nullptr, &fenceB_));
    VkSemaphoreCreateInfo semi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VK_TRY(vkCreateSemaphore(dev_, &semi, nullptr, &acquireSem_));
    VK_TRY(vkCreateSemaphore(dev_, &semi, nullptr, &acquireSem2_));

    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = 8;
    VK_TRY(vkCreateQueryPool(dev_, &qpi, nullptr, &qp_));

    if (!MakeBuffer(metrics_, 64)) return false;
    {
        VkCommandBuffer acbs[kAsync], pcbs[kAsync];
        VkCommandBufferAllocateInfo acai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        acai.commandPool = pool_;
        acai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        acai.commandBufferCount = kAsync;
        VK_TRY(vkAllocateCommandBuffers(dev_, &acai, acbs));
        VK_TRY(vkAllocateCommandBuffers(dev_, &acai, pcbs));
        for (int i = 0; i < kAsync; ++i) {
            af_[i].cb = acbs[i];
            af_[i].cbPre = pcbs[i];
            { VkFenceCreateInfo pfci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VK_TRY(vkCreateFence(dev_, &pfci, nullptr, &af_[i].fencePre)); }
            VkFenceCreateInfo afci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            VK_TRY(vkCreateFence(dev_, &afci, nullptr, &af_[i].fence));
            VK_TRY(vkCreateQueryPool(dev_, &qpi, nullptr, &af_[i].qp));
            VK_TRY(vkCreateSemaphore(dev_, &semi, nullptr, &af_[i].acqA));
            VK_TRY(vkCreateSemaphore(dev_, &semi, nullptr, &af_[i].acqB));
            if (!MakeBuffer(af_[i].metrics, 64)) return false;
        }
    }
    if (!CreateDescriptors()) return false;
    if (!CreatePipelines(assets)) return false;
    return true;
}

// ---------------------------------------------------------------------------------------------
// Descriptor + pipeline
// ---------------------------------------------------------------------------------------------

bool Pipeline::CreateDescriptors() {
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 0.0f;
    VK_TRY(vkCreateSampler(dev_, &sci, nullptr, &sampler_));

    // 0 prev | 1 cur | 2 lowPrev | 3 lowCur | 4 nnIn | 5 nnFlow | 6 flow(storage) | 7 flow(sampled)
    // 8 out | 9 metrics | 10 aux(storage) | 11 aux(sampled)
    const VkDescriptorType CIS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    const VkDescriptorType SI = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const VkDescriptorType SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    const VkDescriptorType types[kBindingCount] = {CIS, CIS, SI, SI, SB, SB, SI, CIS, SI, SB, SI, CIS};
    VkDescriptorSetLayoutBinding b[kBindingCount];
    for (int i = 0; i < kBindingCount; ++i) {
        b[i] = {};
        b[i].binding = static_cast<uint32_t>(i);
        b[i].descriptorType = types[i];
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = kBindingCount;
    dli.pBindings = b;
    VK_TRY(vkCreateDescriptorSetLayout(dev_, &dli, nullptr, &dsl_));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(PushConstants);
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl_;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VK_TRY(vkCreatePipelineLayout(dev_, &pli, nullptr, &pl_));

    VkDescriptorPoolSize sizes[3] = {{CIS, 4 * (2 + 2 * kAsync)}, {SI, 5 * (2 + 2 * kAsync)}, {SB, 3 * (2 + 2 * kAsync)}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 2 + 2 * kAsync;
    dpi.poolSizeCount = 3;
    dpi.pPoolSizes = sizes;
    VK_TRY(vkCreateDescriptorPool(dev_, &dpi, nullptr, &dpool_));

    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = dpool_;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &dsl_;
    VK_TRY(vkAllocateDescriptorSets(dev_, &dai, &ds_));
    for (int i = 0; i < kAsync; ++i) VK_TRY(vkAllocateDescriptorSets(dev_, &dai, &af_[i].ds));
    VK_TRY(vkAllocateDescriptorSets(dev_, &dai, &dsSr_));
    for (int i = 0; i < kAsync; ++i) VK_TRY(vkAllocateDescriptorSets(dev_, &dai, &dsPack_[i]));
    return true;
}

VkPipeline Pipeline::MakeComputePipeline(AAssetManager* assets, const char* name) {
    std::string path = std::string("shaders/") + name + ".comp.spv";
    AAsset* a = AAssetManager_open(assets, path.c_str(), AASSET_MODE_BUFFER);
    if (!a) {
        FailMsg("Không mở được asset " + path);
        return VK_NULL_HANDLE;
    }
    const size_t len = static_cast<size_t>(AAsset_getLength(a));
    std::vector<uint32_t> code((len + 3) / 4);
    memcpy(code.data(), AAsset_getBuffer(a), len);
    AAsset_close(a);

    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = len;
    smi.pCode = code.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(dev_, &smi, nullptr, &mod);
    if (r != VK_SUCCESS) {
        Fail("vkCreateShaderModule", r);
        return VK_NULL_HANDLE;
    }
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    cpi.layout = pl_;
    VkPipeline p = VK_NULL_HANDLE;
    r = vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &cpi, nullptr, &p);
    vkDestroyShaderModule(dev_, mod, nullptr);
    if (r != VK_SUCCESS) {
        Fail(("vkCreateComputePipelines " + std::string(name)).c_str(), r);
        return VK_NULL_HANDLE;
    }
    return p;
}

bool Pipeline::CreatePipelines(AAssetManager* assets) {
    pPre_ = MakeComputePipeline(assets, "preprocess");
    pBlock_ = MakeComputePipeline(assets, "blockmatch");
    pFlowPack_ = MakeComputePipeline(assets, "flowpack");
    pWarp_ = MakeComputePipeline(assets, "warp");
    pNnPack_ = MakeComputePipeline(assets, "nnpack");   // không bắt buộc: thiếu thì chỉ dùng được model đầu vào float
    return pPre_ && pBlock_ && pFlowPack_ && pWarp_;
}

void Pipeline::UpdateDescriptors(VkImageView prev, VkImageView cur) {
    const VkImageLayout RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const VkImageLayout GEN = VK_IMAGE_LAYOUT_GENERAL;
    VkDescriptorImageInfo ii[9] = {
        {sampler_, prev, RO},               // 0
        {sampler_, cur, RO},                // 1
        {VK_NULL_HANDLE, lowPrev_.view, GEN},  // 2
        {VK_NULL_HANDLE, lowCur_.view, GEN},   // 3
        {VK_NULL_HANDLE, flow_.view, GEN},     // 6
        {sampler_, flow_.view, GEN},           // 7
        {VK_NULL_HANDLE, out_.view, GEN},      // 8
        {VK_NULL_HANDLE, aux_.view, GEN},      // 10
        {sampler_, aux_.view, GEN},            // 11
    };
    VkDescriptorBufferInfo bi[3] = {
        {nnIn_.buf, 0, VK_WHOLE_SIZE},
        {nnFlow_.buf, 0, VK_WHOLE_SIZE},
        {metrics_.buf, 0, VK_WHOLE_SIZE},
    };
    struct Map { uint32_t binding; VkDescriptorType type; int img; int buf; };
    const VkDescriptorType CIS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    const VkDescriptorType SI = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const VkDescriptorType SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    const Map map[kBindingCount] = {
        {0, CIS, 0, -1}, {1, CIS, 1, -1}, {2, SI, 2, -1},  {3, SI, 3, -1},
        {4, SB, -1, 0},  {5, SB, -1, 1},  {6, SI, 4, -1},  {7, CIS, 5, -1},
        {8, SI, 6, -1},  {9, SB, -1, 2},  {10, SI, 7, -1}, {11, CIS, 8, -1},
    };
    VkWriteDescriptorSet w[kBindingCount];
    for (int i = 0; i < kBindingCount; ++i) {
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[i].dstSet = ds_;
        w[i].dstBinding = map[i].binding;
        w[i].descriptorCount = 1;
        w[i].descriptorType = map[i].type;
        if (map[i].img >= 0) w[i].pImageInfo = &ii[map[i].img];
        if (map[i].buf >= 0) w[i].pBufferInfo = &bi[map[i].buf];
    }
    vkUpdateDescriptorSets(dev_, kBindingCount, w, 0, nullptr);
}

// ---------------------------------------------------------------------------------------------
// Bộ nhớ
// ---------------------------------------------------------------------------------------------

uint32_t Pipeline::FindMemType(uint32_t bits, VkMemoryPropertyFlags want) const {
    for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i) {
        if (((bits >> i) & 1u) && (memProps_.memoryTypes[i].propertyFlags & want) == want) return i;
    }
    return UINT32_MAX;
}

void Pipeline::DestroyImg(Img& im) {
    if (im.view) vkDestroyImageView(dev_, im.view, nullptr);
    if (im.img) vkDestroyImage(dev_, im.img, nullptr);
    if (im.mem) vkFreeMemory(dev_, im.mem, nullptr);
    im = Img{};
}

bool Pipeline::MakeImage(Img& im, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage) {
    DestroyImg(im);
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_TRY(vkCreateImage(dev_, &ci, nullptr, &im.img));

    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(dev_, im.img, &mr);
    uint32_t mt = FindMemType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) mt = FindMemType(mr.memoryTypeBits, 0);
    if (mt == UINT32_MAX) return FailMsg("Không có memory type cho image");
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mt;
    VK_TRY(vkAllocateMemory(dev_, &mai, nullptr, &im.mem));
    VK_TRY(vkBindImageMemory(dev_, im.img, im.mem, 0));

    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = im.img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_TRY(vkCreateImageView(dev_, &vi, nullptr, &im.view));
    im.w = w;
    im.h = h;
    return true;
}

void Pipeline::DestroyBuf(Buf& b) {
    if (b.ptr) vkUnmapMemory(dev_, b.mem);
    if (b.buf) vkDestroyBuffer(dev_, b.buf, nullptr);
    if (b.mem) vkFreeMemory(dev_, b.mem, nullptr);
    b = Buf{};
}

bool Pipeline::MakeBuffer(Buf& b, VkDeviceSize size) {
    DestroyBuf(b);
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = size;
    ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_TRY(vkCreateBuffer(dev_, &ci, nullptr, &b.buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev_, b.buf, &mr);
    const uint32_t mt = FindMemType(
        mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX) return FailMsg("Không có memory host-visible+coherent");
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mt;
    VK_TRY(vkAllocateMemory(dev_, &mai, nullptr, &b.mem));
    VK_TRY(vkBindBufferMemory(dev_, b.buf, b.mem, 0));
    VK_TRY(vkMapMemory(dev_, b.mem, 0, VK_WHOLE_SIZE, 0, &b.ptr));
    memset(b.ptr, 0, static_cast<size_t>(size));
    b.size = size;
    return true;
}

bool Pipeline::TransitionToGeneral(const std::vector<VkImage>& images) {
    VK_TRY(vkResetCommandBuffer(cmdInit_, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_TRY(vkBeginCommandBuffer(cmdInit_, &bi));
    std::vector<VkImageMemoryBarrier> bs;
    for (VkImage img : images) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = 0;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        bs.push_back(b);
    }
    vkCmdPipelineBarrier(cmdInit_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, static_cast<uint32_t>(bs.size()), bs.data());
    VK_TRY(vkEndCommandBuffer(cmdInit_));
    return SubmitAndWait(cmdInit_, fenceA_);
}

bool Pipeline::EnsureOut(uint32_t w, uint32_t h) {
    if (out_.w == w && out_.h == h && out_.img) return true;
    vkDeviceWaitIdle(dev_);
    if (!MakeImage(out_, w, h, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
        return false;
    }
    return TransitionToGeneral({out_.img});
}

bool Pipeline::Configure(int procW, int procH) {
    std::lock_guard<std::mutex> lk(mu_);
    if (procW <= 0 || procH <= 0 || (procW % 32) != 0 || (procH % 32) != 0) {
        return FailMsg("procW/procH phải là bội số 32");
    }
    if (procW == procW_ && procH == procH_) return true;
    vkDeviceWaitIdle(dev_);
    curPrev_ = curCur_ = nullptr;
    procW_ = procW;
    procH_ = procH;
    flowW_ = procW / 2;
    flowH_ = procH / 2;
    const VkFormat f8 = VK_FORMAT_R8G8B8A8_UNORM;
    const VkFormat f16 = VK_FORMAT_R16G16B16A16_SFLOAT;
    if (!MakeImage(lowPrev_, procW_, procH_, f8, VK_IMAGE_USAGE_STORAGE_BIT)) return false;
    if (!MakeImage(lowCur_, procW_, procH_, f8, VK_IMAGE_USAGE_STORAGE_BIT)) return false;
    const VkImageUsageFlags su = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!MakeImage(flow_, flowW_, flowH_, f16, su)) return false;
    if (!MakeImage(aux_, flowW_, flowH_, f16, su)) return false;
    if (!MakeBuffer(nnIn_, static_cast<VkDeviceSize>(6) * procW_ * procH_ * sizeof(float))) return false;
    if (!MakeBuffer(nnFlow_, static_cast<VkDeviceSize>(5) * flowW_ * flowH_ * sizeof(float))) return false;
    return TransitionToGeneral({lowPrev_.img, lowCur_.img, flow_.img, aux_.img});
}

float* Pipeline::NnInput(size_t* bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (bytes) *bytes = static_cast<size_t>(nnIn_.size);
    return static_cast<float*>(nnIn_.ptr);
}

float* Pipeline::NnFlow(size_t* bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (bytes) *bytes = static_cast<size_t>(nnFlow_.size);
    return static_cast<float*>(nnFlow_.ptr);
}

// ---------------------------------------------------------------------------------------------
// AHardwareBuffer -> VkImage
// ---------------------------------------------------------------------------------------------

Pipeline::Ahb* Pipeline::ImportAhb(AHardwareBuffer* ahb) {
    uint64_t id = 0;
    AHardwareBuffer_getId(ahb, &id);
    auto it = ahb_.find(id);
    if (it != ahb_.end()) return &it->second;

    AHardwareBuffer_Desc desc;
    AHardwareBuffer_describe(ahb, &desc);

    VkAndroidHardwareBufferFormatPropertiesANDROID fmt{
        VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID};
    VkAndroidHardwareBufferPropertiesANDROID props{VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID};
    props.pNext = &fmt;
    VkResult r = pfnGetAhbProps_(dev_, ahb, &props);
    if (r != VK_SUCCESS) {
        Fail("vkGetAndroidHardwareBufferPropertiesANDROID", r);
        return nullptr;
    }
    if (fmt.format == VK_FORMAT_UNDEFINED) {
        FailMsg("AHardwareBuffer dùng external format (cần YCbCr), chưa hỗ trợ");
        return nullptr;
    }

    Ahb a;
    VkExternalMemoryImageCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.pNext = &ext;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt.format;
    ci.extent = {desc.width, desc.height, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    r = vkCreateImage(dev_, &ci, nullptr, &a.img);
    if (r != VK_SUCCESS) {
        Fail("vkCreateImage(AHB)", r);
        return nullptr;
    }

    VkImportAndroidHardwareBufferInfoANDROID imp{VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID};
    imp.buffer = ahb;
    VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    ded.pNext = &imp;
    ded.image = a.img;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = &ded;
    mai.allocationSize = props.allocationSize;
    mai.memoryTypeIndex = FindMemType(props.memoryTypeBits, 0);
    r = vkAllocateMemory(dev_, &mai, nullptr, &a.mem);
    if (r == VK_SUCCESS) r = vkBindImageMemory(dev_, a.img, a.mem, 0);
    if (r != VK_SUCCESS) {
        Fail("import AHB memory", r);
        if (a.mem) vkFreeMemory(dev_, a.mem, nullptr);
        vkDestroyImage(dev_, a.img, nullptr);
        return nullptr;
    }

    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = a.img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    r = vkCreateImageView(dev_, &vi, nullptr, &a.view);
    if (r != VK_SUCCESS) {
        Fail("vkCreateImageView(AHB)", r);
        vkFreeMemory(dev_, a.mem, nullptr);
        vkDestroyImage(dev_, a.img, nullptr);
        return nullptr;
    }
    a.w = desc.width;
    a.h = desc.height;
    return &(ahb_[id] = a);
}

void Pipeline::DestroyAhbCache() {
    DrainAsync();
    for (auto it = ahb_.begin(); it != ahb_.end();) {
        if (it->second.internal) { ++it; continue; }   // ảnh HR của SR do SrInit sở hữu
        vkDestroyImageView(dev_, it->second.view, nullptr);
        vkDestroyImage(dev_, it->second.img, nullptr);
        vkFreeMemory(dev_, it->second.mem, nullptr);
        it = ahb_.erase(it);
    }
    curPrev_ = curCur_ = nullptr;
}

// ---------------------------------------------------------------------------------------------
// Swapchain
// ---------------------------------------------------------------------------------------------

bool Pipeline::SetSurface(ANativeWindow* window) {
    std::lock_guard<std::mutex> lk(mu_);
    vkDeviceWaitIdle(dev_);
    DestroySwapchain();
    if (surface_ != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(inst_, surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
    }
    if (window_) ANativeWindow_release(window_);
    window_ = window;
    scDirty_ = false;
    if (!window_) return true;
    return CreateSwapchain();
}

void Pipeline::DestroySwapchain() {
    DrainAsync();
    for (VkSemaphore s : renderDone_) vkDestroySemaphore(dev_, s, nullptr);
    renderDone_.clear();
    scImages_.clear();
    if (sc_ != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(dev_, sc_, nullptr);
        sc_ = VK_NULL_HANDLE;
    }
}

bool Pipeline::CreateSwapchain() {
    if (!window_) return true;
    if (surface_ == VK_NULL_HANDLE) {
        VkAndroidSurfaceCreateInfoKHR si{VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR};
        si.window = window_;
        VK_TRY(vkCreateAndroidSurfaceKHR(inst_, &si, nullptr, &surface_));
    }
    VkBool32 supported = VK_FALSE;
    VK_TRY(vkGetPhysicalDeviceSurfaceSupportKHR(pd_, qf_, surface_, &supported));
    if (!supported) return FailMsg("Queue không present được lên Surface này");

    VkSurfaceCapabilitiesKHR caps;
    VK_TRY(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd_, surface_, &caps));
    if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        return FailMsg("Swapchain không hỗ trợ TRANSFER_DST");
    }

    uint32_t fn = 0;
    VK_TRY(vkGetPhysicalDeviceSurfaceFormatsKHR(pd_, surface_, &fn, nullptr));
    std::vector<VkSurfaceFormatKHR> fmts(fn);
    VK_TRY(vkGetPhysicalDeviceSurfaceFormatsKHR(pd_, surface_, &fn, fmts.data()));
    if (fmts.empty()) return FailMsg("Không có surface format");
    VkSurfaceFormatKHR chosen = fmts[0];
    for (const auto& f : fmts) {
        if (f.format == VK_FORMAT_R8G8B8A8_UNORM) { chosen = f; break; }
    }
    if (chosen.format != VK_FORMAT_R8G8B8A8_UNORM) {
        for (const auto& f : fmts) {
            if (f.format == VK_FORMAT_B8G8R8A8_UNORM) { chosen = f; break; }
        }
    }

    VkExtent2D ext;
    ext.width = static_cast<uint32_t>(std::max(1, ANativeWindow_getWidth(window_)));
    ext.height = static_cast<uint32_t>(std::max(1, ANativeWindow_getHeight(window_)));
    ext.width = std::clamp(ext.width, caps.minImageExtent.width, std::max(caps.minImageExtent.width, caps.maxImageExtent.width));
    ext.height = std::clamp(ext.height, caps.minImageExtent.height, std::max(caps.minImageExtent.height, caps.maxImageExtent.height));

    uint32_t imageCount = std::max(5u, caps.minImageCount);
    if (caps.maxImageCount > 0 && imageCount > caps.maxImageCount) imageCount = caps.maxImageCount;

    VkCompositeAlphaFlagBitsKHR composite = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if (!(caps.supportedCompositeAlpha & composite)) {
        const VkCompositeAlphaFlagBitsKHR alts[] = {
            VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR, VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
            VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR};
        for (auto c : alts) {
            if (caps.supportedCompositeAlpha & c) { composite = c; break; }
        }
    }
    const VkSurfaceTransformFlagBitsKHR pre =
        (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
            ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
            : caps.currentTransform;

    VkSwapchainCreateInfoKHR sc{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sc.surface = surface_;
    sc.minImageCount = imageCount;
    sc.imageFormat = chosen.format;
    sc.imageColorSpace = chosen.colorSpace;
    sc.imageExtent = ext;
    sc.imageArrayLayers = 1;
    sc.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    sc.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sc.preTransform = pre;
    sc.compositeAlpha = composite;
    sc.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sc.clipped = VK_TRUE;
    VK_TRY(vkCreateSwapchainKHR(dev_, &sc, nullptr, &sc_));

    uint32_t cnt = 0;
    VK_TRY(vkGetSwapchainImagesKHR(dev_, sc_, &cnt, nullptr));
    scImages_.resize(cnt);
    VK_TRY(vkGetSwapchainImagesKHR(dev_, sc_, &cnt, scImages_.data()));
    renderDone_.resize(cnt);
    VkSemaphoreCreateInfo semi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (uint32_t i = 0; i < cnt; ++i) {
        VK_TRY(vkCreateSemaphore(dev_, &semi, nullptr, &renderDone_[i]));
    }
    scExtent_ = ext;
    LOGI("Swapchain %ux%u, %u ảnh, format %d", ext.width, ext.height, cnt, static_cast<int>(chosen.format));
    return true;
}

// ---------------------------------------------------------------------------------------------
// Lệnh dùng chung
// ---------------------------------------------------------------------------------------------

bool Pipeline::SubmitAndWait(VkCommandBuffer cb, VkFence fence) {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VK_TRY(vkQueueSubmit(queue_, 1, &si, fence));
    VK_TRY(vkWaitForFences(dev_, 1, &fence, VK_TRUE, UINT64_MAX));
    VK_TRY(vkResetFences(dev_, 1, &fence));
    return true;
}

// Nhận quyền sở hữu ảnh từ producer ngoài (compositor) trước khi sample.
void Pipeline::CmdAcquire(VkCommandBuffer cb, Ahb* a) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    if (a->internal) {   // ảnh HR của SR: cùng hàng đợi, chỉ đổi layout GENERAL -> READ_ONLY
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = a->img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b);
        return;
    }
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    b.dstQueueFamilyIndex = qf_;
    b.image = a->img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b);
}

// Trả ảnh về producer sau khi dùng xong.
void Pipeline::CmdRelease(VkCommandBuffer cb, Ahb* a) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    if (a->internal) {
        b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = a->img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b);
        return;
    }
    b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b.dstAccessMask = 0;
    b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = qf_;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    b.image = a->img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b);
}

void Pipeline::CmdMemBarrier(VkCommandBuffer cb, VkPipelineStageFlags dstStages, VkAccessFlags dstAccess) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = dstAccess;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dstStages, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

bool Pipeline::ReadTimestamps(uint32_t first, uint32_t count, double* msOut) {
    if (!tsValid_ || count < 2) return false;
    uint64_t t[8] = {};
    VkResult r = vkGetQueryPoolResults(dev_, qp_, first, count, sizeof(uint64_t) * count, t,
                                       sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (r != VK_SUCCESS) return false;
    for (uint32_t i = 0; i + 1 < count; ++i) {
        const uint64_t d = ((t[i + 1] & tsMask_) - (t[i] & tsMask_)) & tsMask_;
        msOut[i] = static_cast<double>(d) * tsPeriod_ / 1e6;
    }
    return true;
}

// Ghi lệnh blit out_ -> ảnh swapchain idx rồi chuyển layout sang PRESENT.
void Pipeline::CmdBlitOut(VkCommandBuffer cb, uint32_t idx, VkImage srcImg, uint32_t sw, uint32_t sh) {
    VkImage dst = scImages_[idx];
    VkImageMemoryBarrier toDst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    toDst.srcAccessMask = 0;
    toDst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toDst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toDst.image = dst;
    toDst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &toDst);
    VkImageBlit region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.srcOffsets[1] = {static_cast<int32_t>(sw), static_cast<int32_t>(sh), 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstOffsets[1] = {static_cast<int32_t>(scExtent_.width), static_cast<int32_t>(scExtent_.height), 1};
    vkCmdBlitImage(cb, srcImg, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   1, &region, VK_FILTER_LINEAR);
    VkImageMemoryBarrier toPresent = toDst;
    toPresent.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toPresent.dstAccessMask = 0;
    toPresent.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toPresent.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &toPresent);
}

// ---------------------------------------------------------------------------------------------
// Đường GPU bất đồng bộ
// ---------------------------------------------------------------------------------------------

bool Pipeline::ReadTimestampsFrom(VkQueryPool qp, uint32_t first, uint32_t count, double* msOut) {
    if (!tsValid_ || count < 2) return false;
    uint64_t t[8] = {};
    VkResult r = vkGetQueryPoolResults(dev_, qp, first, count, sizeof(uint64_t) * count, t,
                                       sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (r != VK_SUCCESS) return false;
    for (uint32_t i = 0; i + 1 < count; ++i) {
        const uint64_t d = ((t[i + 1] & tsMask_) - (t[i] & tsMask_)) & tsMask_;
        msOut[i] = static_cast<double>(d) * tsPeriod_ / 1e6;
    }
    return true;
}

void Pipeline::DrainAsync() {
    bool any = false;
    for (auto& f : af_) {
        if (f.inflight) {
            vkWaitForFences(dev_, 1, &f.fence, VK_TRUE, UINT64_MAX);
            vkResetFences(dev_, 1, &f.fence);
            f.inflight = false;
            any = true;
        }
    }
    if (any) doneSeq_ = submitSeq_;
}

void Pipeline::PollAsync() {
    for (auto& f : af_) {
        if (!f.inflight) continue;
        if (vkGetFenceStatus(dev_, f.fence) != VK_SUCCESS) continue;
        double ms[2] = {0, 0};
        if (ReadTimestampsFrom(f.qp, 0, 3, ms)) {
            stats_[0] = static_cast<float>(ms[0]);
            stats_[1] = static_cast<float>(ms[1]);
        }
        double wms[1] = {0};
        const int fi = static_cast<int>(&f - af_);
        if (ReadTimestampsFrom(f.qp, 3, 2, wms))
            stats_[2] = static_cast<float>(wms[0] + (clMsSlot_[fi] > 0 ? clMsSlot_[fi] : 0.0));
        vkResetFences(dev_, 1, &f.fence);
        f.inflight = false;
        if (f.seq > doneSeq_) doneSeq_ = f.seq;
    }
}

int64_t Pipeline::DoneSeq() {
    std::lock_guard<std::mutex> lk(mu_);
    PollAsync();
    return static_cast<int64_t>(doneSeq_);
}

bool Pipeline::EnsureAsync(uint32_t outW, uint32_t outH) {
    if (afProcW_ == procW_ && afProcH_ == procH_ && afOutW_ == outW && afOutH_ == outH && af_[0].out.img) return true;
    DrainAsync();
    vkDeviceWaitIdle(dev_);
    const VkFormat f8 = VK_FORMAT_R8G8B8A8_UNORM;
    const VkFormat f16 = VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkImageUsageFlags su = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    std::vector<VkImage> imgs;
    for (auto& f : af_) {
        if (!MakeImage(f.lowPrev, procW_, procH_, f8, VK_IMAGE_USAGE_STORAGE_BIT)) return false;
        if (!MakeImage(f.lowCur, procW_, procH_, f8, VK_IMAGE_USAGE_STORAGE_BIT)) return false;
        if (!MakeImage(f.flow, flowW_, flowH_, f16, su)) return false;
        if (!MakeImage(f.out, outW, outH, f8, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) return false;
        if (!MakeImage(f.aux, flowW_, flowH_, f16, su)) return false;
        if (!MakeBuffer(f.nnIn, static_cast<VkDeviceSize>(6) * procW_ * procH_ * sizeof(float))) return false;
        if (!MakeBuffer(f.nnFlow, static_cast<VkDeviceSize>(5) * flowW_ * flowH_ * sizeof(float))) return false;
        imgs.push_back(f.lowPrev.img); imgs.push_back(f.lowCur.img);
        imgs.push_back(f.flow.img); imgs.push_back(f.out.img); imgs.push_back(f.aux.img);
    }
    if (!TransitionToGeneral(imgs)) return false;
    afProcW_ = procW_; afProcH_ = procH_; afOutW_ = outW; afOutH_ = outH;
    return true;
}

void Pipeline::UpdateDescriptorsFor(AFrame& f, VkImageView prev, VkImageView cur) {
    const VkImageLayout RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const VkImageLayout GEN = VK_IMAGE_LAYOUT_GENERAL;
    VkDescriptorImageInfo ii[9] = {
        {sampler_, prev, RO},
        {sampler_, cur, RO},
        {VK_NULL_HANDLE, f.lowPrev.view, GEN},
        {VK_NULL_HANDLE, f.lowCur.view, GEN},
        {VK_NULL_HANDLE, f.flow.view, GEN},
        {sampler_, f.flow.view, GEN},
        {VK_NULL_HANDLE, f.out.view, GEN},
        {VK_NULL_HANDLE, f.aux.view, GEN},
        {sampler_, f.aux.view, GEN},
    };
    VkDescriptorBufferInfo bi[3] = {
        {f.nnIn.buf, 0, VK_WHOLE_SIZE},
        {f.nnFlow.buf, 0, VK_WHOLE_SIZE},
        {f.metrics.buf, 0, VK_WHOLE_SIZE},
    };
    struct Map { uint32_t binding; VkDescriptorType type; int img; int buf; };
    const VkDescriptorType CIS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    const VkDescriptorType SI = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const VkDescriptorType SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    const Map map[kBindingCount] = {
        {0, CIS, 0, -1}, {1, CIS, 1, -1}, {2, SI, 2, -1},  {3, SI, 3, -1},
        {4, SB, -1, 0},  {5, SB, -1, 1},  {6, SI, 4, -1},  {7, CIS, 5, -1},
        {8, SI, 6, -1},  {9, SB, -1, 2},  {10, SI, 7, -1}, {11, CIS, 8, -1},
    };
    VkWriteDescriptorSet w[kBindingCount];
    for (int i = 0; i < kBindingCount; ++i) {
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[i].dstSet = f.ds;
        w[i].dstBinding = map[i].binding;
        w[i].descriptorCount = 1;
        w[i].descriptorType = map[i].type;
        if (map[i].img >= 0) w[i].pImageInfo = &ii[map[i].img];
        if (map[i].buf >= 0) w[i].pBufferInfo = &bi[map[i].buf];
    }
    vkUpdateDescriptorSets(dev_, kBindingCount, w, 0, nullptr);
}

int Pipeline::PickSlot() {
    for (int k = 0; k < kAsync; ++k) {
        const int i = (afNext_ + k) % kAsync;
        if (!af_[i].nnBusy) return i;
    }
    return -1;
}

int64_t Pipeline::GpuAsync(AHardwareBuffer* prev, AHardwareBuffer* cur) {
    std::lock_guard<std::mutex> lk(mu_);
    if (procW_ == 0) { FailMsg("GpuAsync gọi trước Configure"); return -1; }
    if (sc_ == VK_NULL_HANDLE || scDirty_) return -1;  // chưa có swapchain: để đường legacy xử lý/dựng lại
    PollAsync();
    if (ahb_.size() > kMaxAhbCache + (srReady_ ? static_cast<size_t>(kSrRing) : 0)) DestroyAhbCache();  // tự Drain trước khi huỷ
    Ahb* a = ImportAhb(prev);
    Ahb* b = a ? ImportAhb(cur) : nullptr;
    if (!a || !b) return -1;
    if (!EnsureAsync(b->w, b->h)) return -1;

    const int si = PickSlot();
    if (si < 0) return -1;
    AFrame& F = af_[si];
    if (F.inflight) {  // khung cũ nhất trong vòng — thường đã xong từ lâu
        vkWaitForFences(dev_, 1, &F.fence, VK_TRUE, UINT64_MAX);
        PollAsync();
        if (F.inflight) { vkResetFences(dev_, 1, &F.fence); F.inflight = false; }
    }
    const auto tAcq = Clock::now();
    uint32_t idxA = 0, idxB = 0;
    VkResult r1 = vkAcquireNextImageKHR(dev_, sc_, kAcquireTimeoutNs, F.acqA, VK_NULL_HANDLE, &idxA);
    if (r1 != VK_SUCCESS && r1 != VK_SUBOPTIMAL_KHR) {
        if (r1 == VK_ERROR_OUT_OF_DATE_KHR) scDirty_ = true;
        return -1;
    }
    VkResult r2 = vkAcquireNextImageKHR(dev_, sc_, kAcquireTimeoutNs, F.acqB, VK_NULL_HANDLE, &idxB);
    if (r2 != VK_SUCCESS && r2 != VK_SUBOPTIMAL_KHR) { scDirty_ = true; return -1; }
    // SUBOPTIMAL không phải lỗi: Android hay báo thế liên tục (khác pre-transform); dựng lại swapchain mỗi khung làm pipeline chậm ~4x.
    const double acqMs = MsSince(tAcq);

    memset(F.metrics.ptr, 0, 64);
    UpdateDescriptorsFor(F, a->view, b->view);

    PushConstants pc{};
    pc.srcW = static_cast<int32_t>(b->w);
    pc.srcH = static_cast<int32_t>(b->h);
    pc.lowW = procW_;
    pc.lowH = procH_;
    pc.flowW = flowW_;
    pc.flowH = flowH_;
    pc.outW = static_cast<int32_t>(F.out.w);
    pc.outH = static_cast<int32_t>(F.out.h);
    pc.t = 0.5f;
    pc.mode = 1;
    pc.useNN = 0;
    pc.flowScaleX = 1.0f / static_cast<float>(procW_);
    pc.flowScaleY = 1.0f / static_cast<float>(procH_);
    pc.staticThr = tuneStatic_.load();
    pc.occThr = tuneOcc_.load();
    pc.pad0 = tuneFlags_.load();

    VkCommandBuffer cb = F.cb;
    if (vkResetCommandBuffer(cb, 0) != VK_SUCCESS) { scDirty_ = true; return -1; }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) { scDirty_ = true; return -1; }
    if (tsValid_) {
        vkCmdResetQueryPool(cb, F.qp, 0, 8);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, F.qp, 0);
    }
    CmdAcquire(cb, a);
    if (b != a) CmdAcquire(cb, b);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_, 0, 1, &F.ds, 0, nullptr);
    vkCmdPushConstants(cb, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pc);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pPre_);
    vkCmdDispatch(cb, CeilDiv(procW_, 8), CeilDiv(procH_, 8), 1);
    CmdMemBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (tsValid_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, F.qp, 1);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pBlock_);
    const int bw = static_cast<int>(CeilDiv(procW_, kBlock));
    const int bh = static_cast<int>(CeilDiv(procH_, kBlock));
    vkCmdDispatch(cb, CeilDiv(bw, 8), CeilDiv(bh, 8), 1);
    CmdMemBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    if (tsValid_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, F.qp, 2);

    // Khung nội suy -> ảnh A
    if (tsValid_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, F.qp, 3);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pWarp_);
    vkCmdDispatch(cb, CeilDiv(static_cast<int>(F.out.w), 8), CeilDiv(static_cast<int>(F.out.h), 8), 1);
    CmdMemBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    if (tsValid_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, F.qp, 4);
    CmdBlitOut(cb, idxA, F.out.img, F.out.w, F.out.h);
    // Khung thật -> ảnh B
    VkMemoryBarrier war{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    war.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    war.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &war, 0, nullptr, 0, nullptr);
    pc.mode = 0;
    vkCmdPushConstants(cb, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pc);
    vkCmdDispatch(cb, CeilDiv(static_cast<int>(F.out.w), 8), CeilDiv(static_cast<int>(F.out.h), 8), 1);
    CmdMemBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    CmdRelease(cb, a);
    if (b != a) CmdRelease(cb, b);
    CmdBlitOut(cb, idxB, F.out.img, F.out.w, F.out.h);
    if (vkEndCommandBuffer(cb) != VK_SUCCESS) { scDirty_ = true; return -1; }

    const VkSemaphore waits[2] = {F.acqA, F.acqB};
    const VkPipelineStageFlags ws[2] = {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT};
    const VkSemaphore sigs[2] = {renderDone_[idxA], renderDone_[idxB]};
    VkSubmitInfo subi{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    subi.waitSemaphoreCount = 2;
    subi.pWaitSemaphores = waits;
    subi.pWaitDstStageMask = ws;
    subi.commandBufferCount = 1;
    subi.pCommandBuffers = &cb;
    subi.signalSemaphoreCount = 2;
    subi.pSignalSemaphores = sigs;
    if (vkQueueSubmit(queue_, 1, &subi, F.fence) != VK_SUCCESS) { FailMsg("submit async"); scDirty_ = true; return -1; }
    F.inflight = true;
    F.seq = ++submitSeq_;
    afNext_ = (si + 1) % kAsync;

    for (uint32_t id : {idxA, idxB}) {
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &renderDone_[id];
        pi.swapchainCount = 1;
        pi.pSwapchains = &sc_;
        pi.pImageIndices = &id;
        const VkResult pr = vkQueuePresentKHR(queue_, &pi);
        if (pr == VK_ERROR_OUT_OF_DATE_KHR) scDirty_ = true;
        else if (pr != VK_SUCCESS && pr != VK_SUBOPTIMAL_KHR) Fail("vkQueuePresentKHR", pr);
    }
    stats_[7] = static_cast<float>(acqMs);
    return static_cast<int64_t>(F.seq);
}


// ---------------------------------------------------------------------------------------------
// Đường NPU dây chuyền
// ---------------------------------------------------------------------------------------------

int Pipeline::NnPre(AHardwareBuffer* prev, AHardwareBuffer* cur) {
    std::lock_guard<std::mutex> lk(mu_);
    if (procW_ == 0) { FailMsg("NnPre gọi trước Configure"); return -1; }
    if (sc_ == VK_NULL_HANDLE || scDirty_) return -1;
    PollAsync();
    if (ahb_.size() > kMaxAhbCache + (srReady_ ? static_cast<size_t>(kSrRing) : 0)) DestroyAhbCache();
    Ahb* a = ImportAhb(prev);
    Ahb* b = a ? ImportAhb(cur) : nullptr;
    if (!a || !b) return -1;
    if (!EnsureAsync(b->w, b->h)) return -1;

    const int si = PickSlot();
    if (si < 0) return -2;
    AFrame& F = af_[si];
    if (F.inflight) {
        vkWaitForFences(dev_, 1, &F.fence, VK_TRUE, UINT64_MAX);
        PollAsync();
        if (F.inflight) { vkResetFences(dev_, 1, &F.fence); F.inflight = false; }
    }
    memset(F.metrics.ptr, 0, 64);
    UpdateDescriptorsFor(F, a->view, b->view);

    PushConstants pc{};
    pc.srcW = static_cast<int32_t>(b->w);
    pc.srcH = static_cast<int32_t>(b->h);
    pc.lowW = procW_;
    pc.lowH = procH_;
    pc.flowW = flowW_;
    pc.flowH = flowH_;
    pc.outW = static_cast<int32_t>(F.out.w);
    pc.outH = static_cast<int32_t>(F.out.h);
    pc.t = 0.5f;
    pc.mode = 1;
    pc.useNN = 1;
    pc.flowScaleX = 1.0f / static_cast<float>(procW_);
    pc.flowScaleY = 1.0f / static_cast<float>(procH_);
    pc.staticThr = tuneStatic_.load();
    pc.occThr = tuneOcc_.load();
    pc.pad0 = tuneFlags_.load();

    VkCommandBuffer cb = F.cbPre;
    if (vkResetCommandBuffer(cb, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) return -1;
    if (tsValid_) {
        vkCmdResetQueryPool(cb, F.qp, 0, 8);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, F.qp, 0);
    }
    CmdAcquire(cb, a);
    if (b != a) CmdAcquire(cb, b);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_, 0, 1, &F.ds, 0, nullptr);
    vkCmdPushConstants(cb, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pc);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pPre_);
    vkCmdDispatch(cb, CeilDiv(procW_, 8), CeilDiv(procH_, 8), 1);
    if (nnInt8_) RecordNnPack(cb);
    // Chế độ OpenCL: chép prev/cur sang buffer dma_buf tuyến tính cho OpenCL.
    clPacked_[si] = false;
    if (clMode_ && cl_ && pPack_ && EnsureClSlots() && clSlotOk_[si]) {
        const VkImageLayout RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkDescriptorImageInfo ii[2] = {{sampler_, a->view, RO}, {sampler_, b->view, RO}};
        VkDescriptorBufferInfo bb[2] = {{clPrev_[si].buf, 0, VK_WHOLE_SIZE}, {clCur_[si].buf, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet w[4];
        for (int k = 0; k < 4; ++k) {
            w[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w[k].dstSet = dsPack_[si];
            w[k].descriptorCount = 1;
        }
        w[0].dstBinding = 0; w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[0].pImageInfo = &ii[0];
        w[1].dstBinding = 1; w[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[1].pImageInfo = &ii[1];
        w[2].dstBinding = 4; w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[2].pBufferInfo = &bb[0];
        w[3].dstBinding = 5; w[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[3].pBufferInfo = &bb[1];
        vkUpdateDescriptorSets(dev_, 4, w, 0, nullptr);
        CmdExtBarrier(cb, clPrev_[si].buf, true, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        CmdExtBarrier(cb, clCur_[si].buf, true, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_, 0, 1, &dsPack_[si], 0, nullptr);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pPack_);
        vkCmdDispatch(cb, CeilDiv(static_cast<int>(F.out.w), 8), CeilDiv(static_cast<int>(F.out.h), 8), 1);
        CmdExtBarrier(cb, clPrev_[si].buf, false, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        CmdExtBarrier(cb, clCur_[si].buf, false, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        clPacked_[si] = true;
    }
    CmdMemBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
    if (tsValid_) {
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, F.qp, 1);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, F.qp, 2);  // không có block-match: giữ cho PollAsync đọc hợp lệ
    }
    if (vkEndCommandBuffer(cb) != VK_SUCCESS) return -1;
    VkSubmitInfo si2{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si2.commandBufferCount = 1;
    si2.pCommandBuffers = &cb;
    if (vkQueueSubmit(queue_, 1, &si2, F.fencePre) != VK_SUCCESS) { FailMsg("submit nnpre"); return -1; }
    F.preInflight = true;
    F.nnBusy = true;
    F.pa = prev; F.pb = cur;
    afNext_ = (si + 1) % kAsync;
    return si;
}

bool Pipeline::NnWait(int slot) {
    VkFence f;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot < 0 || slot >= kAsync || !af_[slot].preInflight) return false;
        f = af_[slot].fencePre;
    }
    const VkResult r = vkWaitForFences(dev_, 1, &f, VK_TRUE, 200'000'000ull);
    std::lock_guard<std::mutex> lk(mu_);
    if (r != VK_SUCCESS) return false;
    vkResetFences(dev_, 1, &f);
    af_[slot].preInflight = false;
    return true;
}

float* Pipeline::NnInputOf(int slot, size_t* bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= kAsync) return nullptr;
    if (bytes) *bytes = static_cast<size_t>(af_[slot].nnIn.size);
    return static_cast<float*>(af_[slot].nnIn.ptr);
}

float* Pipeline::NnFlowOf(int slot, size_t* bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= kAsync) return nullptr;
    if (bytes) *bytes = static_cast<size_t>(af_[slot].nnFlow.size);
    return static_cast<float*>(af_[slot].nnFlow.ptr);
}

int64_t Pipeline::NnPost(int slot) {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= kAsync) return -1;
    AFrame& F = af_[slot];
    if (!F.nnBusy) return -1;
    auto giveUp = [&]() { F.nnBusy = false; return static_cast<int64_t>(-1); };
    if (sc_ == VK_NULL_HANDLE || scDirty_) return giveUp();
    Ahb* a = ImportAhb(F.pa);
    Ahb* b = a ? ImportAhb(F.pb) : nullptr;
    if (!a || !b) return giveUp();

    const auto tAcq = Clock::now();
    uint32_t idxA = 0, idxB = 0;
    VkResult r1 = vkAcquireNextImageKHR(dev_, sc_, kAcquireTimeoutNs, F.acqA, VK_NULL_HANDLE, &idxA);
    if (r1 != VK_SUCCESS && r1 != VK_SUBOPTIMAL_KHR) {
        if (r1 == VK_ERROR_OUT_OF_DATE_KHR) scDirty_ = true;
        return giveUp();
    }
    VkResult r2 = vkAcquireNextImageKHR(dev_, sc_, kAcquireTimeoutNs, F.acqB, VK_NULL_HANDLE, &idxB);
    if (r2 != VK_SUCCESS && r2 != VK_SUBOPTIMAL_KHR) { scDirty_ = true; return giveUp(); }
    const double acqMs = MsSince(tAcq);

    PushConstants pc{};
    pc.srcW = static_cast<int32_t>(b->w);
    pc.srcH = static_cast<int32_t>(b->h);
    pc.lowW = procW_;
    pc.lowH = procH_;
    pc.flowW = flowW_;
    pc.flowH = flowH_;
    pc.outW = static_cast<int32_t>(F.out.w);
    pc.outH = static_cast<int32_t>(F.out.h);
    pc.t = 0.5f;
    pc.mode = 1;
    pc.useNN = 1;
    pc.flowScaleX = 1.0f / static_cast<float>(procW_);
    pc.flowScaleY = 1.0f / static_cast<float>(procH_);
    pc.staticThr = tuneStatic_.load();
    pc.occThr = tuneOcc_.load();
    pc.pad0 = tuneFlags_.load();

    // Chế độ OpenCL: flowpack + warp chạy trên OpenCL (đọc prev/cur từ dma_buf, ghi khung ra vào dma_buf).
    bool clDone = false;
    clMsSlot_[slot] = -1;
    if (clPacked_[slot] && clMode_ && cl_) {
        double clMs = -1; std::string err;
        const size_t flowBytes = static_cast<size_t>(5) * flowW_ * flowH_ * sizeof(float);
        if (cl_->Run(slot, &pc, static_cast<const float*>(F.nnFlow.ptr), flowBytes, F.metrics.ptr, &clMs, &err)) {
            clDone = true; clErrStreak_ = 0; clMsSlot_[slot] = clMs;
        } else if (++clErrStreak_ >= 3) {
            clMode_ = false;
            SetClInfo("OpenCL lỗi 3 lần liền, đã tắt (dùng Vulkan): " + err);
        } else {
            SetClInfo("OpenCL lỗi (khung này dùng Vulkan): " + err);
        }
    }
    clPacked_[slot] = false;

    VkCommandBuffer cb = F.cb;
    if (vkResetCommandBuffer(cb, 0) != VK_SUCCESS) { scDirty_ = true; return giveUp(); }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) { scDirty_ = true; return giveUp(); }
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_, 0, 1, &F.ds, 0, nullptr);
    vkCmdPushConstants(cb, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pc);
    if (clDone) {
        // Khung nội suy do OpenCL ghi -> chép vào ảnh A.
        if (tsValid_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, F.qp, 3);
        CmdExtBarrier(cb, clOut_[slot].buf, true, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy c{};
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {F.out.w, F.out.h, 1};
        vkCmdCopyBufferToImage(cb, clOut_[slot].buf, F.out.img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        CmdExtBarrier(cb, clOut_[slot].buf, false, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkMemoryBarrier tb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        tb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        tb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &tb, 0, nullptr, 0, nullptr);
        if (tsValid_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, F.qp, 4);
    } else {
    // flow NPU (buffer) -> ảnh flow/aux
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pFlowPack_);
    vkCmdDispatch(cb, CeilDiv(flowW_, 8), CeilDiv(flowH_, 8), 1);
    CmdMemBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    // Khung nội suy -> ảnh A
    if (tsValid_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, F.qp, 3);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pWarp_);
    vkCmdDispatch(cb, CeilDiv(static_cast<int>(F.out.w), 8), CeilDiv(static_cast<int>(F.out.h), 8), 1);
    CmdMemBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    if (tsValid_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, F.qp, 4);
    }
    CmdBlitOut(cb, idxA, F.out.img, F.out.w, F.out.h);
    VkMemoryBarrier war{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    war.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    war.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &war, 0, nullptr, 0, nullptr);
    pc.mode = 0;
    vkCmdPushConstants(cb, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pc);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pWarp_);
    vkCmdDispatch(cb, CeilDiv(static_cast<int>(F.out.w), 8), CeilDiv(static_cast<int>(F.out.h), 8), 1);
    CmdMemBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    CmdRelease(cb, a);
    if (b != a) CmdRelease(cb, b);
    CmdBlitOut(cb, idxB, F.out.img, F.out.w, F.out.h);
    if (vkEndCommandBuffer(cb) != VK_SUCCESS) { scDirty_ = true; return giveUp(); }

    const VkSemaphore waits[2] = {F.acqA, F.acqB};
    const VkPipelineStageFlags ws[2] = {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT};
    const VkSemaphore sigs[2] = {renderDone_[idxA], renderDone_[idxB]};
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 2;
    si.pWaitSemaphores = waits;
    si.pWaitDstStageMask = ws;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    si.signalSemaphoreCount = 2;
    si.pSignalSemaphores = sigs;
    if (vkQueueSubmit(queue_, 1, &si, F.fence) != VK_SUCCESS) { FailMsg("submit nnpost"); scDirty_ = true; return giveUp(); }
    F.inflight = true;
    F.nnBusy = false;
    F.seq = ++submitSeq_;

    for (uint32_t id : {idxA, idxB}) {
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &renderDone_[id];
        pi.swapchainCount = 1;
        pi.pSwapchains = &sc_;
        pi.pImageIndices = &id;
        const VkResult pr = vkQueuePresentKHR(queue_, &pi);
        if (pr == VK_ERROR_OUT_OF_DATE_KHR) scDirty_ = true;
        else if (pr != VK_SUCCESS && pr != VK_SUBOPTIMAL_KHR) Fail("vkQueuePresentKHR", pr);
    }
    stats_[7] = static_cast<float>(acqMs);
    return static_cast<int64_t>(F.seq);
}

// ---------------------------------------------------------------------------------------------
// Giai đoạn 1
// ---------------------------------------------------------------------------------------------

int Pipeline::Begin(AHardwareBuffer* prev, AHardwareBuffer* cur, bool nn, bool blockMatch) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto t0 = Clock::now();
    if (fusedPending_) { fusedPending_ = false; scDirty_ = true; }  // Finish không được gọi: ảnh swapchain đã acquire bị bỏ => dựng lại
    if (procW_ == 0) {
        FailMsg("Begin gọi trước Configure");
        return kBeginError;
    }
    if (ahb_.size() > kMaxAhbCache + (srReady_ ? static_cast<size_t>(kSrRing) : 0)) DestroyAhbCache();
    Ahb* a = ImportAhb(prev);
    Ahb* b = a ? ImportAhb(cur) : nullptr;
    if (!a || !b) return kBeginError;
    if (!EnsureOut(b->w, b->h)) return kBeginError;
    curPrev_ = a;
    curCur_ = b;
    UpdateDescriptors(a->view, b->view);
    memset(metrics_.ptr, 0, 64);

    pc_ = PushConstants{};
    pc_.srcW = static_cast<int32_t>(b->w);
    pc_.srcH = static_cast<int32_t>(b->h);
    pc_.lowW = procW_;
    pc_.lowH = procH_;
    pc_.flowW = flowW_;
    pc_.flowH = flowH_;
    pc_.outW = static_cast<int32_t>(out_.w);
    pc_.outH = static_cast<int32_t>(out_.h);
    pc_.t = 0.5f;
    pc_.mode = 1;
    pc_.useNN = nn ? 1 : 0;
    pc_.flowScaleX = 1.0f / static_cast<float>(procW_);
    pc_.flowScaleY = 1.0f / static_cast<float>(procH_);
    pc_.staticThr = tuneStatic_.load();
    pc_.occThr = tuneOcc_.load();
    pc_.pad0 = tuneFlags_.load();

    // Đường gộp (GPU block-match): lấy trước 2 ảnh swapchain, dựng cả khung nội suy lẫn khung thật trong 1 lần gửi GPU.
    bool fused = false;  // đã thay bằng GpuAsync
    uint32_t idxA = 0, idxB = 0;
    if (fused) {
        const VkResult r1 = vkAcquireNextImageKHR(dev_, sc_, kAcquireTimeoutNs, acquireSem_, VK_NULL_HANDLE, &idxA);
        if (r1 != VK_SUCCESS && r1 != VK_SUBOPTIMAL_KHR) {
            if (r1 == VK_ERROR_OUT_OF_DATE_KHR) scDirty_ = true;
            fused = false;
        } else {
            const VkResult r2 = vkAcquireNextImageKHR(dev_, sc_, kAcquireTimeoutNs, acquireSem2_, VK_NULL_HANDLE, &idxB);
            if (r2 != VK_SUCCESS && r2 != VK_SUBOPTIMAL_KHR) { scDirty_ = true; return kBeginError; }
        }
    }

    VkCommandBuffer cb = cmdPre_;
    if (vkResetCommandBuffer(cb, 0) != VK_SUCCESS) { FailMsg("reset cmdPre"); return kBeginError; }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) { FailMsg("begin cmdPre"); return kBeginError; }
    if (tsValid_) {
        vkCmdResetQueryPool(cb, qp_, 0, 8);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp_, 0);
    }
    CmdAcquire(cb, a);
    if (b != a) CmdAcquire(cb, b);

    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_, 0, 1, &ds_, 0, nullptr);
    vkCmdPushConstants(cb, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pc_);

    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pPre_);
    vkCmdDispatch(cb, CeilDiv(procW_, 8), CeilDiv(procH_, 8), 1);
    if (nnInt8_ && pc_.useNN != 0) RecordNnPack(cb);
    CmdMemBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT);
    if (tsValid_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp_, 1);

    if (blockMatch) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pBlock_);
        const int bw = static_cast<int>(CeilDiv(procW_, kBlock));
        const int bh = static_cast<int>(CeilDiv(procH_, kBlock));
        vkCmdDispatch(cb, CeilDiv(bw, 8), CeilDiv(bh, 8), 1);
        CmdMemBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT);
    }
    if (tsValid_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp_, 2);
    if (fused) {
        // Khung nội suy -> ảnh A
        if (tsValid_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp_, 3);
        pc_.mode = 1;
        vkCmdPushConstants(cb, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pc_);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pWarp_);
        vkCmdDispatch(cb, CeilDiv(static_cast<int>(out_.w), 8), CeilDiv(static_cast<int>(out_.h), 8), 1);
        CmdMemBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        if (tsValid_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp_, 4);
        CmdBlitOut(cb, idxA, out_.img, out_.w, out_.h);
        // Khung thật -> ảnh B (out_ phải đọc xong bởi blit trước khi ghi đè)
        VkMemoryBarrier war{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        war.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        war.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &war, 0, nullptr, 0, nullptr);
        pc_.mode = 0;
        vkCmdPushConstants(cb, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pc_);
        vkCmdDispatch(cb, CeilDiv(static_cast<int>(out_.w), 8), CeilDiv(static_cast<int>(out_.h), 8), 1);
        CmdMemBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        CmdRelease(cb, a);
        if (b != a) CmdRelease(cb, b);
        CmdBlitOut(cb, idxB, out_.img, out_.w, out_.h);
        pc_.mode = 1;
    }
    if (vkEndCommandBuffer(cb) != VK_SUCCESS) { FailMsg("end cmdPre"); if (fused) scDirty_ = true; return kBeginError; }
    if (fused) {
        const VkSemaphore waits[2] = {acquireSem_, acquireSem2_};
        const VkPipelineStageFlags ws[2] = {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT};
        const VkSemaphore sigs[2] = {renderDone_[idxA], renderDone_[idxB]};
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = 2;
        si.pWaitSemaphores = waits;
        si.pWaitDstStageMask = ws;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        si.signalSemaphoreCount = 2;
        si.pSignalSemaphores = sigs;
        if (vkQueueSubmit(queue_, 1, &si, fenceA_) != VK_SUCCESS) { FailMsg("submit fused"); scDirty_ = true; return kBeginError; }
        if (vkWaitForFences(dev_, 1, &fenceA_, VK_TRUE, UINT64_MAX) != VK_SUCCESS) { scDirty_ = true; return kBeginError; }
        vkResetFences(dev_, 1, &fenceA_);
        fusedPending_ = true;
        fusedA_ = idxA;
        fusedB_ = idxB;
        double wms[1] = {0};
        if (ReadTimestamps(3, 2, wms)) stats_[2] = static_cast<float>(wms[0]);
    } else if (!SubmitAndWait(cb, fenceA_)) {
        return kBeginError;
    }

    double ms[2] = {0, 0};
    if (ReadTimestamps(0, 3, ms)) {
        stats_[0] = static_cast<float>(ms[0]);
        stats_[1] = blockMatch ? static_cast<float>(ms[1]) : 0.f;
    }

    const uint32_t* m = static_cast<const uint32_t*>(metrics_.ptr);
    const float meanDiff = static_cast<float>(m[0]) / (255.0f * static_cast<float>(procW_) * static_cast<float>(procH_));
    float boundaryFrac = 0.f, residual = 0.f;
    if (blockMatch && m[2] > 0) {
        boundaryFrac = static_cast<float>(m[1]) / static_cast<float>(m[2]);
        residual = static_cast<float>(m[3]) / (255.0f * static_cast<float>(m[2]));
    }
    stats_[3] = meanDiff;
    stats_[4] = boundaryFrac;
    stats_[5] = residual;
    stats_[6] = static_cast<float>(MsSince(t0));

    if (meanDiff > kSceneCutDiff) return kBeginSceneCut;
    if (blockMatch && boundaryFrac > kLargeMotionFrac) return kBeginLargeMotion;
    return kBeginOk;
}

// ---------------------------------------------------------------------------------------------
// Giai đoạn 2
// ---------------------------------------------------------------------------------------------

bool Pipeline::Finish(bool interp, bool nnFlowReady, float gapMs) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!curPrev_ || !curCur_) return FailMsg("Finish gọi khi chưa có Begin");
    presentWaitMs_ = 0.0;
    if (fusedPending_) {
        fusedPending_ = false;
        bool okf = true;
        if (!interp) {
            // Scene cut / chuyển động quá lớn: ảnh A đang chứa khung nội suy hỏng -> vẽ lại bằng khung thật (out_ đang giữ khung thật).
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VK_TRY(vkResetCommandBuffer(cmdBlit_, 0));
            VK_TRY(vkBeginCommandBuffer(cmdBlit_, &bi));
            CmdBlitOut(cmdBlit_, fusedA_, out_.img, out_.w, out_.h);
            VK_TRY(vkEndCommandBuffer(cmdBlit_));
            if (!SubmitAndWait(cmdBlit_, fenceB_)) okf = false;
        }
        for (uint32_t id : {fusedA_, fusedB_}) {
            VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
            pi.waitSemaphoreCount = 1;
            pi.pWaitSemaphores = &renderDone_[id];
            pi.swapchainCount = 1;
            pi.pSwapchains = &sc_;
            pi.pImageIndices = &id;
            const VkResult pr = vkQueuePresentKHR(queue_, &pi);
            if (pr == VK_ERROR_OUT_OF_DATE_KHR) scDirty_ = true;
            else if (pr != VK_SUCCESS && pr != VK_SUBOPTIMAL_KHR) { Fail("vkQueuePresentKHR", pr); okf = false; }
        }
        stats_[7] = 0.f;
        curPrev_ = curCur_ = nullptr;
        return okf;
    }
    bool ok = true;
    if (interp) {
        ok = OutPass(1, nnFlowReady, /*acquire=*/false, /*release=*/false);
        // Nhịp present: frame thật cách frame nội suy đúng nửa chu kỳ nguồn.
        // Không sleep: swapchain FIFO tự cách hai lần present đúng 1 vsync (= nửa chu kỳ khi màn gấp đôi nguồn).
        // Sleep cộng dồn với chờ vsync làm pipeline chậm và tụt fps.
        (void)gapMs;
    }
    const bool ok2 = OutPass(0, false, /*acquire=*/false, /*release=*/true);
    stats_[7] = static_cast<float>(presentWaitMs_);
    curPrev_ = curCur_ = nullptr;
    return ok && ok2;
}

bool Pipeline::PresentReal(AHardwareBuffer* cur) {
    std::lock_guard<std::mutex> lk(mu_);
    if (procW_ == 0) return FailMsg("PresentReal gọi trước Configure");
    if (ahb_.size() > kMaxAhbCache + (srReady_ ? static_cast<size_t>(kSrRing) : 0)) DestroyAhbCache();
    Ahb* b = ImportAhb(cur);
    if (!b) return false;
    if (!EnsureOut(b->w, b->h)) return false;
    curPrev_ = curCur_ = b;
    UpdateDescriptors(b->view, b->view);
    pc_ = PushConstants{};
    pc_.srcW = static_cast<int32_t>(b->w);
    pc_.srcH = static_cast<int32_t>(b->h);
    pc_.lowW = procW_;
    pc_.lowH = procH_;
    pc_.flowW = flowW_;
    pc_.flowH = flowH_;
    pc_.outW = static_cast<int32_t>(out_.w);
    pc_.outH = static_cast<int32_t>(out_.h);
    presentWaitMs_ = 0.0;
    const bool ok = OutPass(0, false, /*acquire=*/true, /*release=*/true);
    stats_[7] = static_cast<float>(presentWaitMs_);
    curPrev_ = curCur_ = nullptr;
    return ok;
}

// Một lượt: (flow-pack) + warp/blend/occlusion (hoặc chép frame) vào out_, rồi blit lên swapchain và present.
bool Pipeline::OutPass(int mode, bool packFlow, bool acquire, bool release) {
    if (sc_ == VK_NULL_HANDLE && !scDirty_) return true;  // chưa có Surface: bỏ qua im lặng
    if (scDirty_) {
        vkDeviceWaitIdle(dev_);
        DestroySwapchain();
        scDirty_ = false;
        if (!CreateSwapchain()) return false;
    }
    pc_.mode = mode;

    const auto t0 = Clock::now();
    uint32_t idx = 0;
    const VkResult ar = vkAcquireNextImageKHR(dev_, sc_, kAcquireTimeoutNs, acquireSem_, VK_NULL_HANDLE, &idx);
    if (ar == VK_ERROR_OUT_OF_DATE_KHR) { scDirty_ = true; return true; }
    if (ar == VK_TIMEOUT || ar == VK_NOT_READY) return true;  // bỏ lượt, không phải lỗi
    if (ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) return Fail("vkAcquireNextImageKHR", ar);

    // 1) Compute
    VK_TRY(vkResetCommandBuffer(cmdWarp_, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_TRY(vkBeginCommandBuffer(cmdWarp_, &bi));
    VkCommandBuffer cb = cmdWarp_;
    if (tsValid_) {
        vkCmdResetQueryPool(cb, qp_, 3, 2);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp_, 3);
    }
    if (acquire) {
        CmdAcquire(cb, curPrev_);
        if (curCur_ != curPrev_) CmdAcquire(cb, curCur_);
    }
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_, 0, 1, &ds_, 0, nullptr);
    vkCmdPushConstants(cb, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pc_);
    if (packFlow) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pFlowPack_);
        vkCmdDispatch(cb, CeilDiv(flowW_, 8), CeilDiv(flowH_, 8), 1);
        CmdMemBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    }
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pWarp_);
    vkCmdDispatch(cb, CeilDiv(static_cast<int>(out_.w), 8), CeilDiv(static_cast<int>(out_.h), 8), 1);
    CmdMemBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    if (release) {
        CmdRelease(cb, curPrev_);
        if (curCur_ != curPrev_) CmdRelease(cb, curCur_);
    }
    if (tsValid_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp_, 4);


    VkImage dst = scImages_[idx];
    VkImageMemoryBarrier toDst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    toDst.srcAccessMask = 0;
    toDst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toDst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toDst.image = dst;
    toDst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &toDst);

    VkImageBlit region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.srcOffsets[1] = {static_cast<int32_t>(out_.w), static_cast<int32_t>(out_.h), 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstOffsets[1] = {static_cast<int32_t>(scExtent_.width), static_cast<int32_t>(scExtent_.height), 1};
    vkCmdBlitImage(cb, out_.img, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   1, &region, VK_FILTER_LINEAR);

    VkImageMemoryBarrier toPresent = toDst;
    toPresent.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toPresent.dstAccessMask = 0;
    toPresent.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toPresent.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &toPresent);
    VK_TRY(vkEndCommandBuffer(cb));

    const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &acquireSem_;
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &renderDone_[idx];
    VK_TRY(vkQueueSubmit(queue_, 1, &si, fenceA_));

    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &renderDone_[idx];
    pi.swapchainCount = 1;
    pi.pSwapchains = &sc_;
    pi.pImageIndices = &idx;
    const VkResult pr = vkQueuePresentKHR(queue_, &pi);
    if (pr == VK_ERROR_OUT_OF_DATE_KHR) {
        scDirty_ = true;
    } else if (pr != VK_SUCCESS && pr != VK_SUBOPTIMAL_KHR) {
        Fail("vkQueuePresentKHR", pr);
    }
    VK_TRY(vkWaitForFences(dev_, 1, &fenceA_, VK_TRUE, UINT64_MAX));
    VK_TRY(vkResetFences(dev_, 1, &fenceA_));
    if (mode == 1) {
        double ms[1] = {0};
        if (ReadTimestamps(3, 2, ms)) stats_[2] = static_cast<float>(ms[0]);
    }
    presentWaitMs_ += MsSince(t0);
    return true;
}

void Pipeline::GetStats(float* out, int n) {
    // Không khoá mu_: GpuAsync có thể đang chờ ảnh swapchain (backpressure); đọc float căn lề là an toàn.
    const int c = std::min(n, 16);
    for (int i = 0; i < c; ++i) out[i] = stats_[i];
}


// ---------------------------------------------------------------------------------------------
// Upscale SR x2 (NPU): sr_pre -> [Kotlin chạy NPU] -> sr_post
// ---------------------------------------------------------------------------------------------

bool Pipeline::SrInit(AAssetManager* assets, int mW, int mH, int scale, int srcW, int srcH, int cropX, int cropY,
                      float inScale, int inZp, float outScale, int outZp, int margin, int ramp) {
    std::lock_guard<std::mutex> lk(mu_);
    srInScale_ = inScale; srInZp_ = inZp; srOutScale_ = outScale; srOutZp_ = outZp; srMargin_ = margin; srRamp_ = ramp < 1 ? 1 : ramp;
    if (srReady_ && srLrW_ == mW && srLrH_ == mH && srScale_ == scale && srSrcW_ == srcW && srSrcH_ == srcH &&
        srCropX_ == cropX && srCropY_ == cropY) return true;
    if (mW <= 0 || mH <= 0 || (scale != 1 && scale != 2) || srcW < mW || srcH < mH) return FailMsg("SrInit: tham số sai");
    vkDeviceWaitIdle(dev_);
    srReady_ = false;
    if (!pSrPre_) pSrPre_ = MakeComputePipeline(assets, "sr_pre");
    if (!pSrPost_) pSrPost_ = MakeComputePipeline(assets, "sr_post");
    if (!pSrPre_ || !pSrPost_) return false;
    if (!cbSr_) {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool_;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VK_TRY(vkAllocateCommandBuffers(dev_, &ai, &cbSr_));
    }
    if (!fenceSr_) {
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_TRY(vkCreateFence(dev_, &fi, nullptr, &fenceSr_));
    }
    srScale_ = scale; srSrcW_ = srcW; srSrcH_ = srcH; srCropX_ = cropX; srCropY_ = cropY;
    srOutW_ = scale == 2 ? mW * 2 : srcW;
    srOutH_ = scale == 2 ? mH * 2 : srcH;
    const VkDeviceSize plane = static_cast<VkDeviceSize>(mW) * mH;
    const VkDeviceSize outCh = static_cast<VkDeviceSize>(3 * scale * scale);
    if (!MakeBuffer(srIn_, (3 * plane + 3) / 4 * 4)) return false;
    if (!MakeBuffer(srOut_, (outCh * plane + 3) / 4 * 4)) return false;
    std::vector<VkImage> imgs;
    for (int i = 0; i < kSrRing; ++i) {
        if (!MakeImage(srHr_[i], static_cast<uint32_t>(srOutW_), static_cast<uint32_t>(srOutH_), VK_FORMAT_R8G8B8A8_UNORM,
                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)) return false;
        imgs.push_back(srHr_[i].img);
    }
    // Ảnh HR cũ (nếu có trong cache) trỏ vào ảnh đã hủy: xóa khỏi cache.
    for (auto it = ahb_.begin(); it != ahb_.end();) { if (it->second.internal) it = ahb_.erase(it); else ++it; }
    if (!TransitionToGeneral(imgs)) return false;
    VkDescriptorBufferInfo bi[2] = {{srIn_.buf, 0, VK_WHOLE_SIZE}, {srOut_.buf, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet w[2];
    for (int i = 0; i < 2; ++i) {
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[i].dstSet = dsSr_;
        w[i].dstBinding = 4 + i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(dev_, 2, w, 0, nullptr);
    srLrW_ = mW; srLrH_ = mH;
    srReady_ = true;
    LOGI("SR sẵn sàng: x%d model %dx%d, nguồn %dx%d, vùng (%d,%d), ra %dx%d", scale, mW, mH, srcW, srcH, cropX, cropY, srOutW_, srOutH_);
    return true;
}

uint8_t* Pipeline::SrIn(size_t* bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!srReady_) return nullptr;
    if (bytes) *bytes = static_cast<size_t>(srIn_.size);
    return static_cast<uint8_t*>(srIn_.ptr);
}

uint8_t* Pipeline::SrOut(size_t* bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!srReady_) return nullptr;
    if (bytes) *bytes = static_cast<size_t>(srOut_.size);
    return static_cast<uint8_t*>(srOut_.ptr);
}

// Ghi lệnh + gửi + chờ xong cho 1 trong 2 bước SR. post=false: sr_pre; post=true: sr_post ra ảnh HR của slot.
bool Pipeline::SrRecord(AHardwareBuffer* lr, VkPipeline pipe, bool post, int slot) {
    Ahb* a = ImportAhb(lr);
    if (!a) return false;
    if (static_cast<int>(a->w) != srSrcW_ || static_cast<int>(a->h) != srSrcH_) {
        return FailMsg("khung chụp " + std::to_string(a->w) + "x" + std::to_string(a->h) + " khác cỡ nguồn SR " +
                       std::to_string(srSrcW_) + "x" + std::to_string(srSrcH_));
    }
    Img& hr = srHr_[slot];
    VkDescriptorImageInfo ii[2] = {{sampler_, a->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                   {VK_NULL_HANDLE, hr.view, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet w[2];
    w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w[0].dstSet = dsSr_; w[0].dstBinding = 0; w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[0].pImageInfo = &ii[0];
    w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w[1].dstSet = dsSr_; w[1].dstBinding = 8; w[1].descriptorCount = 1;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; w[1].pImageInfo = &ii[1];
    vkUpdateDescriptorSets(dev_, post ? 2 : 1, w, 0, nullptr);

    struct SrPC {
        int32_t lrW, lrH, outW, outH, words, scale;
        float inScale, outScale;
        int32_t inZp, outZp, cropX, cropY, margin, ramp, p5, p6;
    } pc{};
    static_assert(sizeof(SrPC) == 64, "SrPC phải 64 byte");
    pc.lrW = srLrW_; pc.lrH = srLrH_; pc.outW = srOutW_; pc.outH = srOutH_; pc.scale = srScale_;
    pc.words = static_cast<int32_t>((3ll * srLrW_ * srLrH_ + 3) / 4);
    pc.inScale = srInScale_; pc.outScale = srOutScale_; pc.inZp = srInZp_; pc.outZp = srOutZp_;
    pc.cropX = srCropX_; pc.cropY = srCropY_; pc.margin = srMargin_; pc.ramp = srRamp_;

    VK_TRY(vkResetCommandBuffer(cbSr_, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_TRY(vkBeginCommandBuffer(cbSr_, &bi));
    CmdAcquire(cbSr_, a);
    vkCmdBindPipeline(cbSr_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cbSr_, VK_PIPELINE_BIND_POINT_COMPUTE, pl_, 0, 1, &dsSr_, 0, nullptr);
    vkCmdPushConstants(cbSr_, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    if (post) vkCmdDispatch(cbSr_, (pc.outW + 7) / 8, (pc.outH + 7) / 8, 1);
    else vkCmdDispatch(cbSr_, (pc.words + 63) / 64, 1, 1);
    CmdRelease(cbSr_, a);
    // Kết quả ra bộ nhớ chung (CPU đọc) hoặc ảnh HR (GPU đọc ở lần gửi sau).
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cbSr_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    VK_TRY(vkEndCommandBuffer(cbSr_));
    return SubmitAndWait(cbSr_, fenceSr_);
}

bool Pipeline::SrPre(AHardwareBuffer* lr) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!srReady_) return FailMsg("SrPre gọi trước SrInit");
    if (ahb_.size() > kMaxAhbCache + (srReady_ ? static_cast<size_t>(kSrRing) : 0)) DestroyAhbCache();
    return SrRecord(lr, pSrPre_, false, 0);
}

bool Pipeline::SrPost(AHardwareBuffer* lr, AHardwareBuffer* token, int slot) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!srReady_) return FailMsg("SrPost gọi trước SrInit");
    slot = ((slot % kSrRing) + kSrRing) % kSrRing;
    if (!SrRecord(lr, pSrPost_, true, slot)) return false;
    uint64_t id = 0;
    AHardwareBuffer_getId(token, &id);
    auto it = ahb_.find(id);
    if (it != ahb_.end() && !it->second.internal) {   // token từng bị import nhầm như ảnh thật: bỏ
        vkDeviceWaitIdle(dev_);
        vkDestroyImageView(dev_, it->second.view, nullptr);
        vkDestroyImage(dev_, it->second.img, nullptr);
        vkFreeMemory(dev_, it->second.mem, nullptr);
        ahb_.erase(it);
    }
    Ahb e;
    e.img = srHr_[slot].img; e.view = srHr_[slot].view; e.mem = VK_NULL_HANDLE;
    e.w = srHr_[slot].w; e.h = srHr_[slot].h; e.internal = true;
    ahb_[id] = e;
    return true;
}

}  // namespace ff

// ---------------------------------------------------------------------------------------------
// Bench warp Vulkan: cùng dữ liệu và push constant như bench OpenCL (cl/cl_bench.cpp) để so ms công bằng.
#include "bench_pattern.h"

namespace ff {

std::string Pipeline::BenchWarp(int outW, int outH, int procW, int procH, int iters) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!tsValid_) return "Vulkan warp: GPU không hỗ trợ timestamp";
    procW_ = procW; procH_ = procH; flowW_ = procW / 2; flowH_ = procH / 2;
    if (!EnsureAsync(static_cast<uint32_t>(outW), static_cast<uint32_t>(outH))) return "Vulkan warp: lỗi tạo tài nguyên: " + LastError();

    const VkFormat f8 = VK_FORMAT_R8G8B8A8_UNORM, f16 = VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkImageUsageFlags up = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    Img prev, cur, flow, aux;
    VkBuffer stg = VK_NULL_HANDLE; VkDeviceMemory stgMem = VK_NULL_HANDLE;
    std::string result;
    auto cleanup = [&]() {
        vkDeviceWaitIdle(dev_);
        DestroyImg(prev); DestroyImg(cur); DestroyImg(flow); DestroyImg(aux);
        if (stg) vkDestroyBuffer(dev_, stg, nullptr);
        if (stgMem) vkFreeMemory(dev_, stgMem, nullptr);
    };
    if (!MakeImage(prev, outW, outH, f8, up) || !MakeImage(cur, outW, outH, f8, up) ||
        !MakeImage(flow, flowW_, flowH_, f16, up | VK_IMAGE_USAGE_STORAGE_BIT) ||
        !MakeImage(aux, flowW_, flowH_, f16, up | VK_IMAGE_USAGE_STORAGE_BIT)) {
        cleanup(); return "Vulkan warp: lỗi tạo ảnh: " + LastError();
    }

    // Staging: prev | cur | flow | aux
    const VkDeviceSize szF = static_cast<VkDeviceSize>(outW) * outH * 4;
    const VkDeviceSize szL = static_cast<VkDeviceSize>(flowW_) * flowH_ * 8;
    const VkDeviceSize total = szF * 2 + szL * 2;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = total; bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev_, &bci, nullptr, &stg) != VK_SUCCESS) { cleanup(); return "Vulkan warp: lỗi tạo staging"; }
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev_, stg, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = FindMemType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* map = nullptr;
    if (mai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(dev_, &mai, nullptr, &stgMem) != VK_SUCCESS ||
        vkBindBufferMemory(dev_, stg, stgMem, 0) != VK_SUCCESS || vkMapMemory(dev_, stgMem, 0, total, 0, &map) != VK_SUCCESS) {
        cleanup(); return "Vulkan warp: lỗi bộ nhớ staging";
    }
    auto* base = static_cast<uint8_t*>(map);
    bench::FillRgba8(base, outW, outH, false);
    bench::FillRgba8(base + szF, outW, outH, true);
    bench::FillFlowRgba16f(reinterpret_cast<uint16_t*>(base + szF * 2), flowW_, flowH_, outW, outH);
    bench::FillAuxRgba16f(reinterpret_cast<uint16_t*>(base + szF * 2 + szL), flowW_, flowH_);
    vkUnmapMemory(dev_, stgMem);
    std::memset(af_[0].metrics.ptr, 0, static_cast<size_t>(af_[0].metrics.size));

    // Upload + chuyển layout: prev/cur -> READ_ONLY, flow/aux -> GENERAL (giống descriptor thật).
    VkCommandBuffer cb = cmdInit_;
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    Img* imgs[4] = {&prev, &cur, &flow, &aux};
    const VkDeviceSize offs[4] = {0, szF, szF * 2, szF * 2 + szL};
    const VkImageLayout finalL[4] = {VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                     VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL};
    for (int i = 0; i < 4; ++i) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = imgs[i]->img; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        VkBufferImageCopy c{};
        c.bufferOffset = offs[i];
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {imgs[i]->w, imgs[i]->h, 1};
        vkCmdCopyBufferToImage(cb, stg, imgs[i]->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = finalL[i];
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    }
    vkEndCommandBuffer(cb);
    if (!SubmitAndWait(cb, fenceA_)) { cleanup(); return "Vulkan warp: lỗi upload: " + LastError(); }

    // Descriptor của khung 0 nhưng flow/aux trỏ vào ảnh bench.
    AFrame bf = af_[0];
    bf.flow = flow; bf.aux = aux;
    UpdateDescriptorsFor(bf, prev.view, cur.view);

    PushConstants pc{};
    pc.srcW = outW; pc.srcH = outH; pc.lowW = procW_; pc.lowH = procH_;
    pc.flowW = flowW_; pc.flowH = flowH_; pc.outW = outW; pc.outH = outH;
    pc.t = 0.5f; pc.mode = 1; pc.useNN = 1; pc.pad0 = 0;
    pc.flowScaleX = 1.0f / static_cast<float>(procW_);
    pc.flowScaleY = 1.0f / static_cast<float>(procH_);
    pc.staticThr = 0.02f; pc.occThr = 0.14f;

    VkCommandBuffer wcb = af_[0].cb;
    VkQueryPool qp = af_[0].qp;
    double gpuSum = 0, wallSum = 0, gpuMin = 1e30; int n = 0;
    std::vector<double> gpuAll;
    for (int it = 0; it < iters + bench::kWarmup; ++it) {
        vkResetCommandBuffer(wcb, 0);
        vkBeginCommandBuffer(wcb, &bi);
        vkCmdResetQueryPool(wcb, qp, 0, 8);
        vkCmdBindDescriptorSets(wcb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_, 0, 1, &af_[0].ds, 0, nullptr);
        vkCmdPushConstants(wcb, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pc);
        vkCmdBindPipeline(wcb, VK_PIPELINE_BIND_POINT_COMPUTE, pWarp_);
        vkCmdWriteTimestamp(wcb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        vkCmdDispatch(wcb, CeilDiv(outW, 8), CeilDiv(outH, 8), 1);
        vkCmdWriteTimestamp(wcb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        vkEndCommandBuffer(wcb);
        const auto t0 = std::chrono::steady_clock::now();
        if (!SubmitAndWait(wcb, af_[0].fence)) { cleanup(); return "Vulkan warp: lỗi chạy: " + LastError(); }
        const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double ms[1] = {0};
        if (it >= bench::kWarmup && ReadTimestampsFrom(qp, 0, 2, ms)) {
            gpuSum += ms[0]; wallSum += wall; ++n; gpuAll.push_back(ms[0]); gpuMin = std::min(gpuMin, ms[0]);
        }
    }

    // Đọc khung ra (out GENERAL -> buffer host) để so kết quả với OpenCL.
    std::string sum = "out: không đọc được";
    {
        VkBuffer rb = VK_NULL_HANDLE; VkDeviceMemory rbMem = VK_NULL_HANDLE;
        VkBufferCreateInfo rci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        rci.size = szF; rci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT; rci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev_, &rci, nullptr, &rb) == VK_SUCCESS) {
            VkMemoryRequirements rmr; vkGetBufferMemoryRequirements(dev_, rb, &rmr);
            VkMemoryAllocateInfo rai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            rai.allocationSize = rmr.size;
            rai.memoryTypeIndex = FindMemType(rmr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (rai.memoryTypeIndex != UINT32_MAX && vkAllocateMemory(dev_, &rai, nullptr, &rbMem) == VK_SUCCESS &&
                vkBindBufferMemory(dev_, rb, rbMem, 0) == VK_SUCCESS) {
                vkResetCommandBuffer(cb, 0);
                vkBeginCommandBuffer(cb, &bi);
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                VkBufferImageCopy c{};
                c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                c.imageExtent = {static_cast<uint32_t>(outW), static_cast<uint32_t>(outH), 1};
                vkCmdCopyImageToBuffer(cb, af_[0].out.img, VK_IMAGE_LAYOUT_GENERAL, rb, 1, &c);
                vkEndCommandBuffer(cb);
                void* rp = nullptr;
                if (SubmitAndWait(cb, fenceA_) && vkMapMemory(dev_, rbMem, 0, szF, 0, &rp) == VK_SUCCESS) {
                    std::vector<uint8_t> curHost(static_cast<size_t>(szF));
                    bench::FillRgba8(curHost.data(), outW, outH, true);
                    sum = bench::Summary(static_cast<uint8_t*>(rp), outW, outH, curHost.data());
                    vkUnmapMemory(dev_, rbMem);
                }
            }
        }
        if (rb) vkDestroyBuffer(dev_, rb, nullptr);
        if (rbMem) vkFreeMemory(dev_, rbMem, nullptr);
    }
    cleanup();
    // Ép EnsureAsync tạo lại lần sau (descriptor khung 0 đang trỏ ảnh đã huỷ).
    afOutW_ = 0;
    if (n == 0) return "Vulkan warp: không đọc được timestamp";
    const double med = bench::Median(gpuAll);
    char buf[200];
    std::snprintf(buf, sizeof(buf), "Vulkan warp: gpu tv %.2f ms (tb %.2f, min %.2f), wall %.2f ms (proc %dx%d, %d lần)",
                  med, gpuSum / n, gpuMin, wallSum / n, procW, procH, n);
    return std::string(buf) + "\n  " + sum;
}


// Tải ảnh RGBA8 (đã MakeImage với SAMPLED|TRANSFER_DST) lên GPU, để layout SHADER_READ_ONLY.
bool Pipeline::UploadRgba8(Img& im, const uint8_t* data) {
    const VkDeviceSize sz = static_cast<VkDeviceSize>(im.w) * im.h * 4;
    VkBuffer stg = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE;
    auto done = [&](bool ok) {
        if (stg) vkDestroyBuffer(dev_, stg, nullptr);
        if (mem) vkFreeMemory(dev_, mem, nullptr);
        return ok;
    };
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = sz; bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev_, &bci, nullptr, &stg) != VK_SUCCESS) return done(false);
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev_, stg, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = FindMemType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* map = nullptr;
    if (mai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(dev_, &mai, nullptr, &mem) != VK_SUCCESS ||
        vkBindBufferMemory(dev_, stg, mem, 0) != VK_SUCCESS || vkMapMemory(dev_, mem, 0, sz, 0, &map) != VK_SUCCESS)
        return done(false);
    std::memcpy(map, data, static_cast<size_t>(sz));
    vkUnmapMemory(dev_, mem);
    VkCommandBuffer cb = cmdInit_;
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = im.img; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    VkBufferImageCopy c{};
    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    c.imageExtent = {im.w, im.h, 1};
    vkCmdCopyBufferToImage(cb, stg, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    vkEndCommandBuffer(cb);
    return done(SubmitAndWait(cb, fenceA_));
}

bool Pipeline::StressOpen(int outW, int outH, int procW, int procH) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!tsValid_) return FailMsg("GPU không hỗ trợ timestamp");
    procW_ = procW; procH_ = procH; flowW_ = procW / 2; flowH_ = procH / 2;
    if (!EnsureAsync(static_cast<uint32_t>(outW), static_cast<uint32_t>(outH))) return false;
    const VkImageUsageFlags up = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    std::vector<uint8_t> px(static_cast<size_t>(outW) * outH * 4);
    for (int i = 0; i < 2; ++i) {
        if (!MakeImage(stressImg_[i], outW, outH, VK_FORMAT_R8G8B8A8_UNORM, up)) return false;
        bench::FillRgba8(px.data(), outW, outH, i == 1);
        if (!UploadRgba8(stressImg_[i], px.data())) return FailMsg("Stress: lỗi tải ảnh");
    }
    // Flow NPU giả: chuyển động đều (kDx,kDy) tính theo pixel proc-res, mask 0.5.
    const size_t plane = static_cast<size_t>(flowW_) * flowH_;
    stressFlow_.assign(plane * 5, 0.f);
    const float fx = 0.5f * bench::kDx * procW / static_cast<float>(outW);
    const float fy = 0.5f * bench::kDy * procH / static_cast<float>(outH);
    for (size_t i = 0; i < plane; ++i) {
        stressFlow_[i] = -fx; stressFlow_[plane + i] = -fy;
        stressFlow_[2 * plane + i] = fx; stressFlow_[3 * plane + i] = fy;
        stressFlow_[4 * plane + i] = 0.5f;
    }
    stressOutW_ = outW; stressOutH_ = outH; stressFrame_ = 0;
    return true;
}

bool Pipeline::StressRun(int frames, double* out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!stressImg_[0].img || frames <= 0) return FailMsg("Stress chưa mở");
    AFrame& F = af_[0];
    PushConstants pc{};
    pc.srcW = stressOutW_; pc.srcH = stressOutH_; pc.lowW = procW_; pc.lowH = procH_;
    pc.flowW = flowW_; pc.flowH = flowH_; pc.outW = stressOutW_; pc.outH = stressOutH_;
    pc.t = 0.5f; pc.mode = 1; pc.useNN = 1; pc.pad0 = 0;
    pc.flowScaleX = 1.0f / static_cast<float>(procW_);
    pc.flowScaleY = 1.0f / static_cast<float>(procH_);
    pc.staticThr = 0.02f; pc.occThr = 0.14f;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    for (int i = 0; i < frames; ++i, ++stressFrame_) {
        const auto t0 = std::chrono::steady_clock::now();
        // Giống khung thật: CPU chép flow NPU vào buffer, reset metrics, cập nhật descriptor theo cặp khung mới.
        std::memcpy(F.nnFlow.ptr, stressFlow_.data(), stressFlow_.size() * sizeof(float));
        std::memset(F.metrics.ptr, 0, 64);
        const int a = static_cast<int>(stressFrame_ & 1);
        UpdateDescriptorsFor(F, stressImg_[a].view, stressImg_[a ^ 1].view);
        VkCommandBuffer cb = F.cb;
        vkResetCommandBuffer(cb, 0);
        vkBeginCommandBuffer(cb, &bi);
        vkCmdResetQueryPool(cb, F.qp, 0, 8);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, F.qp, 0);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_, 0, 1, &F.ds, 0, nullptr);
        vkCmdPushConstants(cb, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants), &pc);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pPre_);
        vkCmdDispatch(cb, CeilDiv(procW_, 8), CeilDiv(procH_, 8), 1);
        CmdMemBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pFlowPack_);
        vkCmdDispatch(cb, CeilDiv(flowW_, 8), CeilDiv(flowH_, 8), 1);
        CmdMemBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pWarp_);
        vkCmdDispatch(cb, CeilDiv(stressOutW_, 8), CeilDiv(stressOutH_, 8), 1);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, F.qp, 1);
        vkEndCommandBuffer(cb);
        if (!SubmitAndWait(cb, F.fence)) return false;
        out[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double ms[1] = {-1};
        ReadTimestampsFrom(F.qp, 0, 2, ms);
        out[frames + i] = ms[0];
    }
    return true;
}

void Pipeline::StressClose() {
    std::lock_guard<std::mutex> lk(mu_);
    vkDeviceWaitIdle(dev_);
    DestroyImg(stressImg_[0]); DestroyImg(stressImg_[1]);
    stressFlow_.clear(); stressFlow_.shrink_to_fit();
    afOutW_ = 0;
}


// ---------------------------------------------------------------------------------------------
// OpenCL (thử nghiệm): Vulkan cấp buffer dma_buf, OpenCL import và tính flowpack + warp.
// ---------------------------------------------------------------------------------------------

void Pipeline::SetClInfo(const std::string& s) {
    std::lock_guard<std::mutex> l(clInfoMu_);
    clInfo_ = s;
}

std::string Pipeline::ClInfo() {
    std::lock_guard<std::mutex> l(clInfoMu_);
    return clInfo_;
}

bool Pipeline::ClActive() { std::lock_guard<std::mutex> lk(mu_); return clMode_ && cl_ != nullptr; }

bool Pipeline::MakeExtBuf(ExtBuf& b, VkDeviceSize size) {
    DestroyExtBuf(b);
    VkExternalMemoryBufferCreateInfo ebi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ebi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.pNext = &ebi;
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev_, &bci, nullptr, &b.buf) != VK_SUCCESS) return false;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev_, b.buf, &mr);
    VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    ded.buffer = b.buf;
    VkExportMemoryAllocateInfo emi{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    emi.pNext = &ded;
    emi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = &emi;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = FindMemType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mai.memoryTypeIndex == UINT32_MAX) mai.memoryTypeIndex = FindMemType(mr.memoryTypeBits, 0);
    if (mai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(dev_, &mai, nullptr, &b.mem) != VK_SUCCESS ||
        vkBindBufferMemory(dev_, b.buf, b.mem, 0) != VK_SUCCESS) { DestroyExtBuf(b); return false; }
    VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    gi.memory = b.mem;
    gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    if (!pfnGetMemoryFd_ || pfnGetMemoryFd_(dev_, &gi, &b.fd) != VK_SUCCESS || b.fd < 0) { DestroyExtBuf(b); return false; }
    b.size = mr.size;
    return true;
}

void Pipeline::DestroyExtBuf(ExtBuf& b) {
    if (b.fd >= 0) close(b.fd);
    if (b.buf) vkDestroyBuffer(dev_, b.buf, nullptr);
    if (b.mem) vkFreeMemory(dev_, b.mem, nullptr);
    b = ExtBuf{};
}

void Pipeline::CmdExtBarrier(VkCommandBuffer cb, VkBuffer buf, bool acquire, VkAccessFlags access, VkPipelineStageFlags stage) {
    VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    b.buffer = buf;
    b.offset = 0;
    b.size = VK_WHOLE_SIZE;
    if (acquire) {
        b.srcAccessMask = 0; b.dstAccessMask = access;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL; b.dstQueueFamilyIndex = qf_;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, stage, 0, 0, nullptr, 1, &b, 0, nullptr);
    } else {
        b.srcAccessMask = access; b.dstAccessMask = 0;
        b.srcQueueFamilyIndex = qf_; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        vkCmdPipelineBarrier(cb, stage, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
    }
}

// Gọi trong mu_. Tạo/tạo lại buffer dma_buf cho 3 khung khi kích thước khung hoặc proc đổi.
bool Pipeline::EnsureClSlots() {
    if (!cl_) return false;
    const uint32_t w = af_[0].out.w, h = af_[0].out.h;
    if (w == 0 || h == 0) return false;
    if (w == clW_ && h == clH_ && procW_ == clProcW_ && procH_ == clProcH_) {
        for (bool ok : clSlotOk_) if (ok) return true;
        return false;
    }
    DrainAsync();
    vkDeviceWaitIdle(dev_);
    for (bool& p : clPacked_) p = false;
    cl_->ReleaseSlots();
    const VkDeviceSize sz = static_cast<VkDeviceSize>(w) * h * 4;
    bool any = false;
    std::string lastErr;
    for (int i = 0; i < kAsync; ++i) {
        clSlotOk_[i] = false;
        if (!MakeExtBuf(clPrev_[i], sz) || !MakeExtBuf(clCur_[i], sz) || !MakeExtBuf(clOut_[i], sz)) {
            lastErr = "Vulkan không cấp/xuất được buffer dma_buf";
            continue;
        }
        std::string err;
        clSlotOk_[i] = cl_->SetupSlot(i, clPrev_[i].fd, clCur_[i].fd, clOut_[i].fd, static_cast<size_t>(sz),
                                      static_cast<int>(w), static_cast<int>(h), static_cast<int>(w * 4), procW_, procH_, &err);
        if (!clSlotOk_[i]) lastErr = err;
        any = any || clSlotOk_[i];
    }
    clW_ = w; clH_ = h; clProcW_ = procW_; clProcH_ = procH_;
    if (!any) SetClInfo("OpenCL không import được dma_buf (dùng Vulkan): " + lastErr);
    else SetClInfo("OpenCL · " + cl_->Describe() + " · " + std::to_string(w) + "x" + std::to_string(h));
    return any;
}

std::string Pipeline::SetClMode(bool on) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!on) { clMode_ = false; SetClInfo("Vulkan"); return "Vulkan"; }
    if (clMode_ && cl_) return ClInfo();
    if (!dmaBufExport_) { SetClInfo("Không bật được OpenCL: Vulkan thiếu VK_EXT_external_memory_dma_buf"); return ClInfo(); }
    if (!pPack_) pPack_ = MakeComputePipeline(assets_, "cl_pack");
    if (!pPack_) { SetClInfo("Không bật được OpenCL: thiếu shader cl_pack"); return ClInfo(); }
    if (!cl_) {
        AAsset* a = assets_ ? AAssetManager_open(assets_, "cl/frame_kernels.cl", AASSET_MODE_BUFFER) : nullptr;
        if (!a) { SetClInfo("Không bật được OpenCL: thiếu cl/frame_kernels.cl"); return ClInfo(); }
        std::string src(static_cast<const char*>(AAsset_getBuffer(a)), static_cast<size_t>(AAsset_getLength(a)));
        AAsset_close(a);
        std::string info;
        cl_ = ffcl::ClEngine::Create(src, &info);
        if (!cl_) { SetClInfo("Không bật được OpenCL: " + info); return ClInfo(); }
    }
    clErrStreak_ = 0;
    clW_ = 0;   // dựng lại slot ở khung kế tiếp
    clMode_ = true;
    SetClInfo("OpenCL · " + cl_->Describe() + " (chờ khung đầu)");
    return ClInfo();
}


// ---------------------------------------------------------------------------------------------
// Tensor NN INT8: nnpack.comp đọc lowPrev/lowCur (preprocess vừa ghi) và ghi 6 kênh int8 vào nnIn.
// ---------------------------------------------------------------------------------------------
void Pipeline::RecordNnPack(VkCommandBuffer cb) {
    CmdMemBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pNnPack_);
    vkCmdDispatch(cb, CeilDiv(procW_ / 4, 8), CeilDiv(procH_, 8), 1);
}

bool Pipeline::SetNnInt8(bool on) {
    std::lock_guard<std::mutex> lk(mu_);
    nnInt8_ = on && pNnPack_ != VK_NULL_HANDLE && procW_ % 4 == 0;
    return nnInt8_ == on;
}

}  // namespace ff
