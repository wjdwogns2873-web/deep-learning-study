(계속 작성중..)

안녕하세요. 오늘은 `cv::VideoCapture` 대신 GStreamer를 사용해서 비디오 디코딩을 해볼 예정입니다.

`cv::VideoCapture`는 CPU 기반으로 동작하며, 내부 버퍼 제어가 어렵고 RTSP/멀티채널 스트리밍 시 병목이나 지연이 발생하기 쉽습니다.

반면 GStreamer를 사용하면 디코딩부터 색 공간 변환(NV12/I420 → BGR/RGB)까지 파이프라인을 세밀하게 통제할 수 있고, 하드웨어 디코더(NVDEC 등)나 제로카피 구조로 확장할 수 있습니다.



먼저 구글 코랩에 GStreamer 플러그인을 설치합니다. 이걸 설치해야 나중에 nvcc나 g++ 컴파일 시 <gst/gst.h> 헤더를 찾을 수 있습니다.
```python
!apt-get update && apt-get install -y \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly \
    gstreamer1.0-libav \
    gstreamer1.0-tools
```

---

다음은 GStreamer의 핵심 3요소입니다.
1. Element (요소): 파이프라인을 구성하는 블록입니다. 데이터를 만드는 Source, 변환하는 Filter/Decoder, 최종 목적지인 Sink로 나뉩니다.
2. Pad: Element와 Element를 연결하는 입출력 단자입니다. (`!` 기호로 연결합니다)
3. Caps (Capabilities): Pad 사이를 흐르는 데이터의 규격(해상도, FPS, 픽셀 포맷 등)을 강제하는 필터입니다.

---

그리고 아래 명령어가 있는데, 상당히 중요합니다. (비디오 파일을 디코딩해서 프레임 정보를 터미널에 찍어보는 테스트입니다.)

```python
!gst-launch-1.0 filesrc location=/content/drive/MyDrive/tools/sample.mp4 ! \
    decodebin ! \
    videoconvert ! \
    video/x-raw,format=BGR ! \
    fakesink silent=false -v | head -n 30
```

`filesrc location=..`: 로컬 mp4 파일을 바이트 덩어리로 읽어들입니다.

`decodebin`: 컨테이너(mp4)를 뜯고(demux), 코덱(H.264/H.265)을 자동으로 찾아 디코딩해 주는 만능 엘리먼트입니다.

`videoconvert`: 디코딩된 영상은 보통 `NV12` or `I420` 포맷입니다. 

하지만 제가 만든 `letterboxBatchKernel` 커널은 3채널 `BGR` 순서를 기대합니다. 따라서 CPU에서 포맷 변환이 필요합니다.

---

<details>
<summary>디코딩 결과 보기</summary>

```text
Setting pipeline to PAUSED ...
Pipeline is PREROLLING ...
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstTypeFindElement:typefind.GstPad:src: caps = video/quicktime, variant=(string)iso
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstTypeFindElement:typefind.GstPad:src: caps = NULL
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstMultiQueue:multiqueue0.GstMultiQueuePad:src_0: caps = audio/mpeg, mpegversion=(int)4, framed=(boolean)true, stream-format=(string)raw, level=(string)2, base-profile=(string)lc, profile=(string)lc, codec_data=(buffer)12100000000000000000000000000000, rate=(int)44100, channels=(int)2
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/avdec_aac:avdec_aac0.GstPad:sink: caps = audio/mpeg, mpegversion=(int)4, framed=(boolean)true, stream-format=(string)raw, level=(string)2, base-profile=(string)lc, profile=(string)lc, codec_data=(buffer)12100000000000000000000000000000, rate=(int)44100, channels=(int)2
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstAacParse:aacparse0.GstPad:src: caps = audio/mpeg, mpegversion=(int)4, framed=(boolean)true, stream-format=(string)raw, level=(string)2, base-profile=(string)lc, profile=(string)lc, codec_data=(buffer)12100000000000000000000000000000, rate=(int)44100, channels=(int)2
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstAacParse:aacparse0.GstPad:sink: caps = audio/mpeg, mpegversion=(int)4, framed=(boolean)true, stream-format=(string)raw, level=(string)2, base-profile=(string)lc, profile=(string)lc, codec_data=(buffer)12100000000000000000000000000000, rate=(int)44100, channels=(int)2
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstMultiQueue:multiqueue0.GstMultiQueuePad:src_1: caps = video/x-h264, stream-format=(string)avc, alignment=(string)au, level=(string)4, profile=(string)high, codec_data=(buffer)01640028ffe1001e67640028acd100780227e5c05a808080a0000003002000000641e306224001000468eb8f2c, width=(int)1920, height=(int)1080, framerate=(fraction)25/1, pixel-aspect-ratio=(fraction)1/1
Redistribute latency...
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstH264Parse:h264parse0.GstPad:src: caps = video/x-h264, stream-format=(string)avc, alignment=(string)au, level=(string)4, profile=(string)high, codec_data=(buffer)01640028ffe1001e67640028acd100780227e5c05a808080a0000003002000000641e306224001000468eb8f2c, width=(int)1920, height=(int)1080, framerate=(fraction)25/1, pixel-aspect-ratio=(fraction)1/1, coded-picture-structure=(string)frame, chroma-format=(string)4:2:0, bit-depth-luma=(uint)8, bit-depth-chroma=(uint)8, colorimetry=(string)bt709, parsed=(boolean)true
Got context from element 'nvh264dec0': gst.cuda.context=context, gst.cuda.context=(GstCudaContext)"\(GstCudaContext\)\ cudacontext1", cuda-device-id=(uint)0;
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstNvH264Dec:nvh264dec0.GstPad:src: caps = video/x-raw(memory:CUDAMemory), format=(string)NV12, width=(int)1920, height=(int)1080, interlace-mode=(string)progressive, multiview-mode=(string)mono, multiview-flags=(GstVideoMultiviewFlagsSet)0:ffffffff:/right-view-first/left-flipped/left-flopped/right-flipped/right-flopped/half-aspect/mixed-mono, pixel-aspect-ratio=(fraction)1/1, colorimetry=(string)bt709, framerate=(fraction)25/1
Redistribute latency...
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstNvH264Dec:nvh264dec0.GstPad:sink: caps = video/x-h264, stream-format=(string)avc, alignment=(string)au, level=(string)4, profile=(string)high, codec_data=(buffer)01640028ffe1001e67640028acd100780227e5c05a808080a0000003002000000641e306224001000468eb8f2c, width=(int)1920, height=(int)1080, framerate=(fraction)25/1, pixel-aspect-ratio=(fraction)1/1, coded-picture-structure=(string)frame, chroma-format=(string)4:2:0, bit-depth-luma=(uint)8, bit-depth-chroma=(uint)8, colorimetry=(string)bt709, parsed=(boolean)true
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstCapsFilter:capsfilter1.GstPad:src: caps = video/x-h264, stream-format=(string)avc, alignment=(string)au, level=(string)4, profile=(string)high, codec_data=(buffer)01640028ffe1001e67640028acd100780227e5c05a808080a0000003002000000641e306224001000468eb8f2c, width=(int)1920, height=(int)1080, framerate=(fraction)25/1, pixel-aspect-ratio=(fraction)1/1, coded-picture-structure=(string)frame, chroma-format=(string)4:2:0, bit-depth-luma=(uint)8, bit-depth-chroma=(uint)8, colorimetry=(string)bt709, parsed=(boolean)true
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstCapsFilter:capsfilter1.GstPad:sink: caps = video/x-h264, stream-format=(string)avc, alignment=(string)au, level=(string)4, profile=(string)high, codec_data=(buffer)01640028ffe1001e67640028acd100780227e5c05a808080a0000003002000000641e306224001000468eb8f2c, width=(int)1920, height=(int)1080, framerate=(fraction)25/1, pixel-aspect-ratio=(fraction)1/1, coded-picture-structure=(string)frame, chroma-format=(string)4:2:0, bit-depth-luma=(uint)8, bit-depth-chroma=(uint)8, colorimetry=(string)bt709, parsed=(boolean)true
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstH264Parse:h264parse0.GstPad:sink: caps = video/x-h264, stream-format=(string)avc, alignment=(string)au, level=(string)4, profile=(string)high, codec_data=(buffer)01640028ffe1001e67640028acd100780227e5c05a808080a0000003002000000641e306224001000468eb8f2c, width=(int)1920, height=(int)1080, framerate=(fraction)25/1, pixel-aspect-ratio=(fraction)1/1
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstMultiQueue:multiqueue0: max-size-buffers = 5
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstMultiQueue:multiqueue0: max-size-time = 0
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstMultiQueue:multiqueue0: max-size-bytes = 8388608
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstMultiQueue:multiqueue0.GstMultiQueuePad:sink_0: caps = audio/mpeg, mpegversion=(int)4, framed=(boolean)true, stream-format=(string)raw, level=(string)2, base-profile=(string)lc, profile=(string)lc, codec_data=(buffer)12100000000000000000000000000000, rate=(int)44100, channels=(int)2
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstAacParse:aacparse0.GstPad:src: caps = audio/mpeg, mpegversion=(int)4, framed=(boolean)true, stream-format=(string)raw, level=(string)2, base-profile=(string)lc, profile=(string)lc, codec_data=(buffer)12100000000000000000000000000000, rate=(int)44100, channels=(int)2
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/avdec_aac:avdec_aac0.GstPad:sink: caps = audio/mpeg, mpegversion=(int)4, framed=(boolean)true, stream-format=(string)raw, level=(string)2, base-profile=(string)lc, profile=(string)lc, codec_data=(buffer)12100000000000000000000000000000, rate=(int)44100, channels=(int)2
Redistribute latency...
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstMultiQueue:multiqueue0.GstMultiQueuePad:sink_1: caps = video/x-h264, stream-format=(string)avc, alignment=(string)au, level=(string)4, profile=(string)high, codec_data=(buffer)01640028ffe1001e67640028acd100780227e5c05a808080a0000003002000000641e306224001000468eb8f2c, width=(int)1920, height=(int)1080, framerate=(fraction)25/1, pixel-aspect-ratio=(fraction)1/1
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstMultiQueue:multiqueue0: max-size-buffers = 5
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstMultiQueue:multiqueue0: max-size-time = 0
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstMultiQueue:multiqueue0: max-size-bytes = 8388608
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/avdec_aac:avdec_aac0.GstPad:src: caps = audio/x-raw, format=(string)F32LE, layout=(string)non-interleaved, rate=(int)44100, channels=(int)2, channel-mask=(bitmask)0x0000000000000003
```
    
</details>

로그엔 아래 두 줄이 있습니다.
```text
Got context from element 'nvh264dec0': gst.cuda.context=context...
/GstPipeline:pipeline0/GstDecodeBin:decodebin0/GstNvH264Dec:nvh264dec0.GstPad:src: caps = video/x-raw(memory:CUDAMemory), format=(string)NV12, width=(int)1920, height=(int)1080...
```
1. NVIDIA 하드웨어 디코더(`nvh264dec0`) 자동 활성화: `decodebin`이 T4 GPU의 하드웨어 비디오 디코더(NVDEC)를 찾아내어 CPU가 아닌 GPU로 1920 x 1080 H.264 영상을 디코딩했습니다.
2. 메모리 위치 (`memory:CUDAMemory`): 디코딩된 프레임이 CPU RAM이 아니라 GPU VRAM(`CUDAMemory`) 위에 `NV12` 포맷으로 올라갔습니다.

---

GStreamer 핵심 C++ API 5가지
1. `gst_init(nullptr, nullptr)`: GStreamer 라이브러리 초기화
2. `gst_parse_launch("... ! appsink name=mysink")`: C++ 객체 생성
3. `gst_bin_get_by_name(GST_BIN(pipeline), "mysink")`: 파이프라인 안에서 `mysink`라는 이름의 appsink 포인터 찾기
4. `gst_app_sink_pull_sample(GST_APP_SINK(sink))`: 프레임 1장(`GstSample`) 꺼내기 (영상 끝나면 nullptr 반환)
5. `gst_buffer_map(buffer, &map, GST_MAP_READ)`: 실제 픽셀 배열 주소(map.data)와 바이트 크기(map.size) 얻기 -> `cv::Mat`으로 감싸기

---

그럼 본격적으로 코드를 짜봅시다.

[13. 4채널 CCTV 실시간 객체 탐지를 위한 동적 배칭.md
](https://github.com/wjdwogns2873-web/deep-learning-study/blob/main/09_%EB%B2%A4%EC%B9%98%EB%A7%88%ED%81%AC_%EB%B3%B4%EA%B3%A0%EC%84%9C/13.%204%EC%B1%84%EB%84%90%20CCTV%20%EC%8B%A4%EC%8B%9C%EA%B0%84%20%EA%B0%9D%EC%B2%B4%20%ED%83%90%EC%A7%80%EB%A5%BC%20%EC%9C%84%ED%95%9C%20%EB%8F%99%EC%A0%81%20%EB%B0%B0%EC%B9%AD.md) 에서 짰던 코드 대부분을 재활용하며, 조금만 바꾸거나 추가하면 됩니다.


1. `CudaUtils.h` 파일에 GStreamer용 커스텀 삭제자를 추가해야 합니다.

GStreamer 객체는 `gst_object_unref`, 샘플은 `gst_sample_unref`로 해제해야 합니다.

```cpp
// CudaUtils.h 하단에 추가
#include <gst/gst.h>

struct GstObjectDeleter {
    void operator()(void* ptr) const {
        if (ptr) gst_object_unref(ptr);
    }
};

struct GstSampleDeleter {
    void operator()(GstSample* ptr) const {
        if (ptr) gst_sample_unref(ptr);
    }
};

template <typename T>
using GstUniquePtr = std::unique_ptr<T, GstObjectDeleter>;
using GstSampleUniquePtr = std::unique_ptr<GstSample, GstSampleDeleter>;
```

2. `GstCapture.h` / `GstCapture.cpp` 추가해야 합니다.

`cv::VideoCapture` 대신 사용할 캡처 클래스입니다.

ㅇ `open()`을 호출시 파이프라인을 `PAUSED` 상태로 올려서 첫 프레임을 받아오기 전에 영상의 실제 `width, height`를 미리 뽑아냅니다.

(그래야 Pinned Memory 크기를 계산할 수 있습니다.)

ㅇ `copySampleTo` 함수를 만들어서 `gst_buffer_map`으로 연 GStreamer 버퍼를 중간 `cv::Mat` 복사 없이 곧바로 슬롯의 Pinned Memory(`h_pinnedSrc`)에 `std::memcpy`로 복사합니다.

<details>
<summary>GstCapture.h / GstCapture.cpp 코드 보기</summary>
    
### `GstCapture.h`
```cpp
#pragma once
#include <string>
#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include "CudaUtils.h"

class GstCapture {
public:
    GstCapture() = default;
    ~GstCapture();

    // 복사 금지, 이동(move)만 허용. std::vector<GstCapture>에 담기 위해 필수.
    GstCapture(const GstCapture&) = delete;
    GstCapture& operator=(const GstCapture&) = delete;
    GstCapture(GstCapture&&) noexcept = default;
    GstCapture& operator=(GstCapture&&) noexcept = default;

    bool open(const std::string& videoPath);
    int getWidth() const { return width_; }
    int getHeight() const { return height_; }

    GstSampleUniquePtr pullSample();
    bool copySampleTo(GstSample* sample, unsigned char* dstPtr, size_t expectedBytes);

    void release();

private:
    GstUniquePtr<GstElement> pipeline_;
    GstUniquePtr<GstElement> sink_;
    int width_ = 0;
    int height_ = 0;
};
```

### `GstCapture.cpp`
```cpp
#include "GstCapture.h"
#include <iostream>
#include <cstring>

GstCapture::~GstCapture() {
    release();
}

bool GstCapture::open(const std::string& videoPath) {
    // 파이프라인 구성 (하드웨어 디코딩 -> BGR 변환 -> appsink)
    std::string pipelineStr =
        "filesrc location=" + videoPath + " ! "
        "decodebin ! "
        "videoconvert ! "
        "video/x-raw,format=BGR ! "
        "appsink name=mysink sync=false max-buffers=2 drop=false";

    GError* error = nullptr;
    GstElement* rawPipeline = gst_parse_launch(pipelineStr.c_str(), &error);
    if (!rawPipeline) {
        std::cerr << "[GstError] 파이프라인 생성 실패: " << (error ? error->message : "unknown") << "\n";
        if (error) g_error_free(error);
        return false;
    }
    pipeline_.reset(rawPipeline);

    GstElement* rawSink = gst_bin_get_by_name(GST_BIN(pipeline_.get()), "mysink");
    if (!rawSink) return false;
    sink_.reset(rawSink);

    gst_element_set_state(pipeline_.get(), GST_STATE_PAUSED);

    GstSampleUniquePtr sample(gst_app_sink_try_pull_preroll(GST_APP_SINK(sink_.get()), 15 * GST_SECOND));
    if (!sample) {
        std::cerr << "[GstError] Preroll 타임아웃: " << videoPath << "\n";
        return false;
    }

    GstCaps* caps = gst_sample_get_caps(sample.get());
    GstStructure* s = gst_caps_get_structure(caps, 0);
    gst_structure_get_int(s, "width", &width_);
    gst_structure_get_int(s, "height", &height_);

    gst_element_set_state(pipeline_.get(), GST_STATE_PLAYING);

    return (width_ > 0 && height_ > 0);
}

GstSampleUniquePtr GstCapture::pullSample() {
    if (!sink_) return nullptr;
    return GstSampleUniquePtr(gst_app_sink_pull_sample(GST_APP_SINK(sink_.get())));
}

bool GstCapture::copySampleTo(GstSample* sample, unsigned char* dstPtr, size_t expectedBytes) {
    if (!sample) return false;

    GstBuffer* buffer = gst_sample_get_buffer(sample);
    GstMapInfo map;
    if (!gst_buffer_map(buffer, &map, GST_MAP_READ)) {
        return false;
    }

    bool ok = false;
    if (map.size == expectedBytes) {
        std::memcpy(dstPtr, map.data, expectedBytes);
        ok = true;
    }

    gst_buffer_unmap(buffer, &map);
    return ok;
}

void GstCapture::release() {
    if (pipeline_) {
        gst_element_set_state(pipeline_.get(), GST_STATE_NULL);
    }
    sink_.reset();
    pipeline_.reset();
}
```
</details>

---

3. `DynamicBatcher`와 `main_obj.cpp` 변경점

ㅇ `main_obj.cpp` 맨 윗줄에 `gst_init(nullptr, nullptr)` 추가
ㅇ `DynamicBatcher.h`에서 `std::vector<cv::VideoCapture> caps_`를 `std::vector<GstCapture> cpas_`로 변경


<details>
<summary>DynamicBatcher.cpp / main_obj.cpp 코드 보기</summary>
    
### `DynamicBatcher.cpp` 추가 포인트
```cpp
    #include "GstCapture.h" // 코드 상단부 추가
```

### `DynamicBatcher.cpp start 함수 및 producerLoop 함수`
```cpp
bool DynamicBatcher::start(...) {
...
    caps_.resize(numStreams_);
    for (int s = 0; s < numStreams_; ++s) {
        if (!caps_[s].open(videoPaths[s])) {
            std::cerr << "[Error] 스트림 " << s << " 열기 실패: " << videoPaths[s] << "\n";
            return false;
        }
    }
    
    // 해상도 가져오는 부분을 수정해 줍니다.
    // outSrcW = static_cast<int>(caps_[0].get(cv::CAP_PROP_FRAME_WIDTH));
    // outSrcH = static_cast<int>(caps_[0].get(cv::CAP_PROP_FRAME_HEIGHT));
    outSrcW = caps_[0].getWidth();
    outSrcH = caps_[0].getHeight();
...
}

void DynamicBatcher::producerLoop(int camId) {
    while (!stopRequested_) {
        // 먼저 GStreamer에서 샘플을 꺼내봅니다. (EOS면 nullptr)
        GstSampleUniquePtr sample = caps_[camId].pullSample();
        if (!sample) {
            std::lock_guard<std::mutex> lock(mtx_);
            activeProducers_--; // 활성화된 카메라 수를 1만큼 감소시킵니다.
            if (activeProducers_ == 0) { // 자기가 마지막으로 종료된 카메라일 때
                // 아직 활성화된 슬롯이 있고, 그 안에 프레임이 1장 이상 있다면
                if (activeSlot_ != nullptr && activeSlot_->actualBatch > 0) {
                    MultiStreamBatchSlot* lastSlot = activeSlot_;
                    lastSlot->readyToFlush = true; // true로 바꿔버리고
                    activeSlot_ = nullptr;
                    trySealAndDispatchLocked(lastSlot); // 마지막으로 filledQueue_로 쏴버립니다.
                }
                if (totalWritersInFlight_ == 0) {
                    allDone_ = true;
                    cvFilled_.notify_all();
                    cvFlush_.notify_all();
                }
            }
            return;
        }
        MultiStreamBatchSlot* mySlot = nullptr; // 각 카메라는 자기만의 mySlot을 가지고 있습니다.
        int myIdx = -1;// 지금 넣고있는 프레임이 현재 슬롯에서 몇 번째 인덱스가 될지 알기 위해 myIdx를 둡니다.
        {
            std::unique_lock<std::mutex> lock(mtx_);
            while (!stopRequested_) {
                if (activeSlot_ == nullptr) {
                    // 활성화된 슬롯이 없을 때 freeQueue_에서 하나 받아옵니다.
                    cvFree_.wait(lock, [&]() { return !freeQueue_.empty() || stopRequested_; });
                    if (stopRequested_) return;
                    activeSlot_ = freeQueue_.front();
                    freeQueue_.pop();
                    // 빈 슬롯이기 때문에 값들을 0으로 초기화하고, readyToFlush도 false로 바꿉니다.
                    activeSlot_->actualBatch = 0;
                    activeSlot_->writersInFlight = 0;
                    activeSlot_->readyToFlush = false;
                }

                // 활성화된 슬롯이 아직 flush 준비가 안 되었고, 배치 수가 아직 targetBatch_보다 모자랄 때입니다.
                if (!activeSlot_->readyToFlush && activeSlot_->actualBatch < targetBatch_) {
                    /*
                    활성화된 슬롯을 mySlot으로 채택하고 현재 채워진 배치 수를 증가시킵니다.
                    그리고 배치 수를 증가시키기 전의 값을 myIdx에 저장합니다. 만약 처음이라면 actualBatch는 0일 테고, 그 값이 myIdx에 들어갑니다.
                    */
                    mySlot = activeSlot_;
                    myIdx = mySlot->actualBatch++;
                    mySlot->writersInFlight++;
                    totalWritersInFlight_++;
                    mySlot->streamIds[myIdx] = camId; // 현재 카메라 스레드의 camId를 넣습니다. 몇번째 프레임이 몇번 카메라에서 왔는지를 알 수 있습니다.

                    /*
                    빈 슬롯에 가장 처음 넣는 경우라면 myIdx는 0이 되는데, 이때의 시각을 firstFrameTime에 기록하고, cvFlush_를 깨웁니다.
                    깨우는 순간 15ms 타임아웃을 시작합니다.
                    */
                    if (myIdx == 0) {
                        mySlot->firstFrameTime = std::chrono::steady_clock::now();
                        cvFlush_.notify_one();
                    }

                    /*
                    가진 슬롯의 배치 수가 targetBatch_(여기서는 16)에 도달하면 flush할 준비가 되었음을 의미합니다.
                    하지만, 16에 도달하기 전에 이미 15ms 타임아웃이 지나버리는 경우가 많아서 이 코드는 탈 일이 거의 없습니다.
                    */
                    if (mySlot->actualBatch == targetBatch_) {
                        mySlot->readyToFlush = true;
                        activeSlot_ = nullptr;
                    }
                    break;
                }
            }
        }

        if (stopRequested_ || !mySlot) break;

        // 2. 이제 mySlot과 myIdx가 확정되었으므로 Pinned Memory로 복사합니다.
        caps_[camId].copySampleTo(
            sample.get(), 
            mySlot->h_pinnedSrc.get() + myIdx * singleSrcBytes_, 
            singleSrcBytes_
        );
        // 이 줄이 끝나고 다음 루프로 넘어가면 sample은 자동으로 gst_sample_unref 됩니다.

        /*
        복사가 끝났으므로 다시 락을 걸고, writers 카운트에 1을 마이너스함으로써 0으로 정상화하고, trySealAndDispatchLocked() 함수를 호출합니다.
        하지만 대부분의 상황에서는 readyToFlush가 아직 false이므로 실제로 filledQueue_에 집어넣지는 못합니다.
        자기가 마지막 16번 째 프레임을 적재한 카메라 스레드일 수도 있으니, 일단 마구마구 찔러보는 겁니다.
        */
        {
            std::lock_guard<std::mutex> lock(mtx_);
            mySlot->writersInFlight--;
            totalWritersInFlight_--;
            trySealAndDispatchLocked(mySlot);

            if (activeProducers_ == 0 && totalWritersInFlight_ == 0) {
                allDone_ = true;
                cvFilled_.notify_all();
                cvFlush_.notify_all();
            }
        }
    }
}
```
</details>

---

근데, 문제가 생겼습니다. CAM0은 네모박스가 그려져 있는데 CAM1~3은 전혀 없습니다.



