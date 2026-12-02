# Fifth experiment — Debiased Contrastive Learning

GradCache-32 (microbatch 4) and X-Pool text-conditioned pooling remain the baseline.

**TODO 02의 내부 파일럿을 완료했다.** DCL은 8GiB에서 완주했고 R@1 진입 기준에 미달했다. 현재 기준은 GradCache-32 + CLIP이며, 다음 검토 후보는 TODO 03이다. [실행 절차와 결과](README.md#fifth-pilot)

## 02. Debiased Contrastive Learning

무작위 배치의 다른 영상·캡션에 의미상 관련된 후보가 섞일 수 있다. DCL에서 이를 가정해 negative 항을 보정하면 8GiB에서 text-to-video R@1이 개선되는지 확인한다. [Chuang et al., NeurIPS 2020, Fig. 3](https://arxiv.org/pdf/2007.00224)

- 각 방향에서 대각선의 한 쌍을 positive로 둔다. 나머지 31개 쌍의 지수 합에서 가정한 positive 기여분을 추정해 차감하고, cosine 유사도 하한으로 보정값을 제한한다. 두 방향의 손실을 평균한다.
- `tau_plus=0.01`로 고정한다. 이 값은 첫 스크리닝에 사용할 가정이며 MSR-VTT의 의미상 false-negative 비율을 측정한 값이 아니다. 비율 가정과 positive 한 쌍의 추정 오차에 따라 보정이 과할 수 있고 이 경우 판정은 이 설정에 한정한다.
- 내부 8K/1K, seed 24, 기존 무작위 순열의 첫 32,000쌍, 배치 32/chunk 4, FP32 및 기존 TF32 조건을 사용한다. 두 군은 사전학습 CLIP과 새 pooling에서 시작하고 1,000 updates 동안 같은 배치, 샘플별 증강, optimizer와 LR 기록을 유지한다. 평가는 각 최종 체크포인트에서 내부 1,000개 질의에 대해 배치 4로 한다.
- 사전 진입 기준은 **DCL−CLIP R@1 ≥ +1.0%p와 8GiB 정상 완주**다. 보조 지표로 R@5/10을 보고한다. 재현 여부는 추가 seed가 필요한 후속 질문이다.

- [x] 양방향 DCL 손실 및 동일 조건으로 실행·재개할 파일럿 명령을 준비했다.
- [x] 실제 데이터 로더에서 CLIP과 DCL의 32,000쌍 노출 해시와 1,000배치 순서 해시가 모두 일치함을 확인했다.
- [x] 2026-12-02 PyTorch 1.8.1 로컬 환경에서 CPU 회귀 테스트 30개를 통과했다. 원 수식과의 loss·gradient 대조, 0 prior에서 CLIP과의 일치, 최대 logit scale에서의 유한성, GradCache gradient 동등성을 확인했다.
- [x] 2026-12-02 DCL 10-step GPU smoke를 완료했다. feature 재계산 검사, 유한한 loss, 체크포인트 저장, 종료 코드 0을 확인했다. 최대 장치 VRAM은 6,584 MiB였다.
- [x] CLIP과 DCL의 1,000 updates 및 내부 1K 검증 평가를 완료했다. 저장된 체크포인트의 배치 순열과 1,000회의 CLIP·pooling 학습률 기록이 일치했다.
- [x] 점수, VRAM, 시간, step·GPU 로그 및 체크포인트 해시를 결과 디렉터리에 보존했다. [실행 기록](results/dcl_pilot_20261202)

**파일럿 판정.** R@1은 CLIP 43.7%, DCL 42.8%로 차이는 −0.9%p였다. R@5는 +0.1%p, R@10은 −0.2%p였다. DCL의 최대 장치 VRAM은 6,636 MiB, 학습 세션은 45분 31초였다. R@1 +1.0%p 기준에 미달해 9K 본 학습은 보류했다. 결론의 범위는 seed 24, 내부 8K/1K, 1,000 updates, `tau_plus=0.01`이다. 평가는 질의별 순위 파일 없이 집계 지표를 저장한 실행이다. [실행 요약](results/dcl_pilot_20261202/run_summary.json)

## Fourth 실험 기록

## 01 후속 파일럿 · seed 24, 내부 8K/1K

`third`의 두 seed에서 기존 셔플로 추가 정답을 받은 학습 쌍은 약 0.32%였고 1K-A R@1 차이는 평균 −0.25%p였다. 이번에는 같은 영상의 서로 다른 캡션을 한 배치에 더 자주 넣었을 때 SupCon이 기존 GradCache-32 + CLIP보다 검색 R@1을 높이는지 확인한다. [이전 실험 기록](results/supcon_20261201/run_summary.json)

| 조건 | 배치 구성 | 손실 | 비교 목적 |
| --- | --- | --- | --- |
| A | 기존 무작위 순열의 첫 32,000쌍 | CLIP | 내부 기준 성능 |
| B | 같은 32,000쌍을 재배열해 배치마다 한 영상의 서로 다른 캡션 두 개 배치 | CLIP | B−A로 배치 구성의 효과 확인 |
| C | B와 같은 배치 순서 및 증강 | SupCon | C−B로 같은 배치에서 정답 처리의 효과 확인 |

**고정 조건.** 이전 margin 파일럿의 학습 영상 8,000개와 내부 검증 질의·영상 1,000개를 재사용한다. 학습 풀 160,000쌍에서 공통 32,000쌍을 비복원 추출한다. 조건별로 같은 사전학습 CLIP과 새 pooling에서 시작하고 1,000회 업데이트한다. 유효 배치 32, GradCache chunk 4, FP32, TF32 활성, CLIP/pooling LR 1e-6/3e-5, AdamW 0.2, warmup 100회 후 cosine을 적용한다. B·C는 배치의 0번·16번 위치에 의도한 두 캡션을 두며 나머지 30개 위치에는 자연 중복을 허용한다.

**CPU에서 확인한 배치 구성.** A는 47/1,000개 배치에서 같은 영상이 중복되며 해당 행은 98/32,000개(0.31%)다. B·C는 1,000/1,000개 배치, 2,112/32,000행(6.60%)이다. CLIP을 쓰는 A·B는 대각선 정답만 사용하고, C는 중복된 행에도 같은 영상의 캡션을 추가 정답으로 사용한다. 세 조건의 노출 해시와 B·C 순서 해시는 각각 일치했다. [재현 명령](README.md#fourth-pilot)

**사전 판정 기준.** 주 지표는 고정된 1,000번째 업데이트의 내부 text-to-video R@1이다. C−A ≥ +1.0%p(질의 10개 순증), C−B > 0, 8GiB GPU 정상 완주를 함께 충족하면 seed 24·25의 9K 본 학습을 검토한다. R@5/10과 B−A도 기록한다. 이 기준은 한 seed로 진행하는 탐색적 선별 기준이다. C가 B만 앞서면 무작위 CLIP 기준을 개선했다고 결론짓기 어렵다. 신호가 약하면 TODO 02로 넘어간다. 공식 1K-A는 이후 본 학습의 최종 평가에 사용한다.

- [x] 실행기 및 sampler 준비. 실제 ID로 분할 격리, 학습 노출량, 순서 일치, 서로 다른 chunk의 추가 정답을 검증했다.
- [x] 2026-12-01 회귀 테스트 27개 통과(종료 코드 0). 실제 영상으로 C의 첫 배치에서 `video1759`의 서로 다른 두 캡션을 디코딩했고, 내부 검증 로더의 첫 배치가 영상 4개 × 12프레임임을 확인했다.
- [x] RTX 3060 Ti에서 C의 10 updates smoke를 완료했다. feature 재계산 검사와 유한한 loss, 체크포인트 저장을 확인했다. 장치 VRAM 최대 6,494 MiB, 71초.
- [x] 2026-12-02 A·B·C의 1,000 updates와 내부 검증 평가를 완료했다.
- [x] 세 조건의 1,000회 LR 기록과 업데이트 수, B·C 체크포인트의 동일 순열, peak VRAM과 세 가지 성능 차이를 확인했다.

### 파일럿 결과 · 2026-12-02

| 조건 | R@1 | R@5 | R@10 | 학습 세션 시간 | 장치 VRAM 최대 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 43.7% | 69.0% | 79.5% | 45분 36초 | 6,667 MiB |
| B | 43.9% | 69.3% | 78.2% | 45분 31초 | 6,667 MiB |
| C | 44.1% | 69.9% | 78.7% | 45분 41초 | 6,667 MiB |
| B−A | +0.2%p | +0.3%p | −1.3%p | | |
| C−B | +0.2%p | +0.6%p | +0.5%p | | |
| C−A | +0.4%p | +0.9%p | −0.8%p | | |

세 조건이 8GiB에서 완주했다. C−B는 양수였고 C−A는 사전 기준인 +1.0%p에 미달했다. 이 파일럿의 판정은 9K 본 학습 보류다. 수치는 seed 24의 내부 8K/1K 파일럿 결과다.

동일 체크포인트의 내부 검증 순위를 수집해 R@1/5/10이 오전 결과와 일치함을 확인했다. R@1에서 B는 A 대비 17질의를 1위로 올리고 15질의를 1위에서 잃었다. C는 A 대비 19개 개선·15개 하락, B 대비 6개 개선·4개 하락이었다. C의 A 대비 R@10 −0.8%p는 10개 개선·18개 하락에서 나왔다. 1위 순증은 작고 상위 10위에는 손실이 있었다.

체크포인트 해시, 학습·평가 시간, 설정 대조 및 질의별 비교 집계를 결과 디렉터리에 보존했다. [실행 요약](results/fourth_caption_batch_20261202/run_summary.json) · [질의별 순위 CSV](results/fourth_caption_batch_20261202)

## Third 실험 기록과 후속 논문 목록

01번의 두 seed 실험과 후속 파일럿을 완료했다. 03–05번은 별도 요청 후 진행한다. [공통 연구 지침](AGENTS.md) · [기존 실행 및 평가 프로토콜](README.md#third-experiment-supcon)

## 01. Supervised Contrastive Learning — 두 seed 실험 완료, 채택 보류

NeurIPS 2020 · 이미지 분류 및 표현 학습

동일 video ID를 공유하는 모든 text-video 조합을 positive로 처리한다. SupCon Eq. (2)의 positive별 log-softmax 평균을 X-Pool의 양방향 loss에 적용한다.

- [x] `--loss supcon` 옵션, GradCache 및 일반/누적 학습 경로 연결
- [x] 회귀 테스트 24개 통과 (`python -m unittest discover -s tests -v`, 종료 코드 0). 고유 ID 배치에서 CLIP 손실·gradient 일치, 중복 ID 배치에서 수식과 일치, 청크 경계를 넘는 positive에서 전체 배치와 GradCache gradient 일치를 확인했다.
- [x] RTX 3060 Ti에서 seed 24·25 각각 10 updates 완료. 두 실행 모두 batch 32, chunk 4, `--loss supcon --check-recompute`에서 유한한 손실, feature 재계산 검사 통과, 체크포인트 저장, 종료 코드 0을 확인했다.
- [x] 9K 학습 데이터와 기존 sampler로 seed별 5 epoch의 배치 순서를 재생해 추가 positive 빈도를 집계했다.

**검수 기록 (2026-11-27).** 아래 5 epoch 수치는 영상 ID를 재생해 집계한 값이다. 당시 GPU 스모크 실행은 seed당 10 updates였다. [검수한 코드 `3f64b19`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/commit/3f64b190799e0ce6430b05fa7dac05796f22e1be)

| Seed | GPU 검증 중 중복 ID 배치 | 5 epoch 중 중복 ID 배치 | 추가 positive를 갖는 학습 쌍 |
| --- | ---: | ---: | ---: |
| 24 | 0 / 10 | 1,432 / 28,125 (5.09%) | 2,915 / 900,000 (0.324%) |
| 25 | 1 / 10 | 1,442 / 28,125 (5.13%) | 2,937 / 900,000 (0.326%) |

Seed 25의 10번째 배치에서 `video6853`의 두 캡션이 서로 다른 청크에 들어가 실제 다중 positive 경로를 검증했다. 로컬 검수 기록은 `outputs/supcon_review_s24/`, `outputs/supcon_review_s25/`의 `monitor_report.json`·`training_steps.csv`와 `outputs/supcon_sampler_review.json`에 있다.

**최종 결과 (2026-12-01).** 기존 sampler에서 동일 video ID를 다중 positive로 처리했다. 1K-A R@1은 seed 24에서 45.2%(−0.2%p), seed 25에서 45.8%(−0.3%p)였다. 평균 −0.25%p로 사전 기준에 미달했다. 두 seed는 8GiB GPU에서 정상 완주했다. [결과표와 해석](README.md#4-비교-및-최종-평가) · [최종 기록](results/supcon_20261201/run_summary.json)

- [x] CLIP 대조군과 조건을 대조하고 text-to-video R@1의 판정 기준을 학습 전에 기록했다. [사전 프로토콜](results/supcon_20261201/protocol.json)
- [x] Seed 24 본 학습 (`supcon32_s24`, 9K, 5 epochs, 28,125 updates)
- [x] Seed 25 본 학습 (`supcon32_s25`, 동일 조건). 같은 GPU에서 seed 24 이후 순차 실행했다.
- [x] 각 seed의 최종 체크포인트에서 `global_step=28125`, `partial_epoch=false`를 확인했다. 대조군과 셔플·학습률을 대조한 뒤 1K-A에서 각각 한 번 평가하고 R@1·5·10 차이를 기록했다.
- [x] 실험 결과·평가 로그·한계를 기록하고 README를 업데이트했다.
- [x] 동일 영상 캡션을 함께 배치하는 후속 검증을 `fourth`의 내부 파일럿으로 설계했다. 실행 상태는 이 문서 상단에 기록한다.

**검수에서 확인한 주의점**

- 각 본 학습은 새 실험 이름과 새 초기화로 시작하고, 이후 해당 run의 `checkpoint-last.pth`에서만 재개한다. 구형 CLIP 체크포인트에 loss 설정과 동반 프로필이 모두 없으면 현재 재개 검사가 SupCon으로의 전환을 허용한다.
- 중복 ID 배치 집계에는 `duplicate_video_batches`를 사용한다. `duplicate_negative_batches`는 SupCon이 positive로 처리한 동일 ID 쌍도 집계하므로 남은 false negative의 지표로 해석할 수 없다.

[논문 읽기](https://arxiv.org/abs/2004.11362)

## 03. Boosting Contrastive Self-Supervised Learning With False Negative Cancellation

WACV 2022 · 자기지도학습

의미적으로 잘못 분류된 Negative를 탐지하고 처리하는 실용적인 방법.

- [ ] 논문 검토 및 X-Pool 적용 설계·구현

[논문 읽기](https://openaccess.thecvf.com/content/WACV2022/html/Huynh_Boosting_Contrastive_Self-Supervised_Learning_With_False_Negative_Cancellation_WACV_2022_paper.html)

## 04. Bayesian Negative Sampling for Recommendation

ICDE 2023 · 추천 시스템

Bayes' Theorem을 활용한 실제 Negative 확률 추정. 다른 도메인의 방법론을 이식한다는 연구 방향에 부합한다.

- [ ] 논문 검토 및 X-Pool 적용 설계·구현

[논문 읽기](https://www.computer.org/csdl/proceedings-article/icde/2023/222700a749/1PByQ69EYmI)

## 05. Improved Probabilistic Image-Text Representations (PCME++)

ICLR 2024 · 확률적 임베딩

임베딩을 확률분포로 확장하고 적은 연산량으로 확률적 거리를 계산하는 방법.

- [ ] 논문 검토 및 X-Pool 적용 설계·구현

[논문 읽기](https://arxiv.org/abs/2305.18171)
