
### 📊 커널 코드(`.cu`)를 활용한 배치 추론 속도 비교
커스텀 CUDA 커널부터 Pinned Memory, 더블 버퍼링까지 단계별로 병목을 해결하며 처리속도를 향상시킨 벤치마크 결과입니다.

| 단계 | 파이프라인 | 순수 GPU 파이프라인 FPS (비디오 디코딩 시간 제외) | 전체 파이프라인 FPS (비디오 디코딩 시간 포함) |
| :--- | :--- | :---: | :---: |
| 1 | 단일 처리(Batch: 1) + 2D 커널 | 143.06 FPS | 72.43 FPS |
| 2 | 32장 배치 + 3D 커널 (Try 1) | 220.73 FPS | 64.46 FPS |
| 3 | 32장 배치 + 3D 커널 + Pinned Memory (Try 2) | 275.02 FPS | 69.01 FPS |
| 4 | 32장 배치 + 3D 커널 + Pinned Memory + 더블 버퍼링 | 270.59 FPS | 82.51 FPS |


👉 [**커널 코드 벤치마크 보고서 바로가기**](https://github.com/wjdwogns2873-web/deep-learning-study/blob/main/09_%EB%B2%A4%EC%B9%98%EB%A7%88%ED%81%AC_%EB%B3%B4%EA%B3%A0%EC%84%9C/12.%EC%BB%A4%EB%84%90%20%EC%BD%94%EB%93%9C%EB%A5%BC%20%ED%99%9C%EC%9A%A9%ED%95%9C%20%EB%B0%B0%EC%B9%98%20%EC%B6%94%EB%A1%A0%20%EC%86%8D%EB%8F%84%20%EB%B9%84%EA%B5%90.md)

---

🌐 **포트폴리오 Web**: http://jaehun-cv.duckdns.org/

---

<details>
<summary>출시 게임 플레이 영상 보기(클릭시 접었다 펴기 가능)</summary>
  
---
  
### 🎮 Elevator (3D Action)

<p align="center">
  <img src="https://github.com/user-attachments/assets/868a39af-db60-4e90-b4c4-f8c57fe628e1" width="100%" alt="Elevator">
</p>

<details>
<summary><b>💡 게임 기획 배경, 규칙 및 특징 (클릭하여 펼치기)</b></summary>

<br>

* **기획 배경**
  * 매일 아침 출근길 엘리베이터를 타며 *"승객들의 목적지 층수 버튼을 플레이어가 직접 외워 누른다면 어떨까?"*라는 아이디어에서 출발했습니다.

* **게임 규칙**
  * **승객 탑승**: 승객이 타면 머리 위 말풍선에 목적지 층수가 잠시 표시됩니다.
  * **기억 & 조작**: 플레이어는 말풍선이 사라지기 전에 층수를 기억하여 우측 엘리베이터 버튼을 눌러야 합니다.
  * **게임 오버**: 좌측 상단 하트(목숨 2개)가 모두 소진되면 Game Over됩니다.

* **개발 포인트 및 성과**
  * **3D 공간 좌표계 & 캐릭터 승하차 이동 로직** 직접 구현
  * 퀄리티를 높이기 위해 유료 에셋 구매 및 무료 엘리베이터 효과음 사용
  * 출시된 3개 유니티 프로젝트 중 **가장 준수한 퀄리티와 3D 구현 경험**을 담은 핵심 프로젝트

</details>

---

<table width="100%">
  <tr>
    <td align="center" width="50%" valign="top">
      <h3>🔴 Red Ball OUT!</h3>
      <img src="https://github.com/user-attachments/assets/d1f1d844-082e-418e-83ce-a024473b28e3" width="75%" alt="Red Ball Out"><br><br>
      <details>
        <summary><b>💡 기획 배경 및 규칙</b></summary>
        <br>
        <div align="left">
          • <b>기획 배경</b>: 직관적인 룰을 구현하기 위한 아이디어<br>
          • <b>게임 규칙</b>: 하단 슬라이드 바 조작으로 상자 길이를 조절하여 빨간 공만 바깥으로 배출 (파란 공 배출 시 Game Over)<br>
          • <b>개발 성과</b>: 유니티 2D 물리 엔진 숙달을 통해 <b>기획부터 출시까지 1~2주 만에 신속 완수</b>
        </div>
      </details>
    </td>
    <td align="center" width="50%" valign="top">
      <h3>🟦 Make a Square!</h3>
      <img src="https://github.com/user-attachments/assets/6d33fdaa-7551-4233-a664-2583f8fbc0e8" width="75%" alt="Make a Square"><br><br>
      <details>
        <summary><b>💡 기획 배경 및 규칙</b></summary>
        <br>
        <div align="left">
          • <b>기획 배경</b>: 타이밍 포착 기반의 정사각형 완성 아이디어<br>
          • <b>게임 규칙</b>: 변하는 선을 포착하여 화면 터치로 정사각형 생성 (크기가 클수록 고득점, 불일치 시 Game Over)<br>
          • <b>개발 성과</b>: **첫 구글 플레이스토어 출시작**으로, 이후 프로젝트 출시를 위한 기초 기반 마련
        </div>
      </details>
    </td>
  </tr>
</table>

👉 [직접 기획한 게임 아이디어 노트 보러가기](https://github.com/wjdwogns2873-web/deep-learning-study/tree/main/game_idea_note)
