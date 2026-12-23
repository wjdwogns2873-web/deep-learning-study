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
