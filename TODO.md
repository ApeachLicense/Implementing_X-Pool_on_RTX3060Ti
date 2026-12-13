# X-Pool 최종 과제 계획

**12월 18일 제출 목표.** RTX 3060 Ti 8GiB에서 X-Pool의 MSR-VTT 1K-A text-to-video R@1을 높이고, 질의 하나에 여러 영상이 맞을 때 점수 분포와 평가가 어떻게 달라지는지 분석한다. 주 비교는 같은 seed의 **5 epoch 마지막 체크포인트**끼리 한다. 현재 기준은 seed 24에서 45.4%, seed 25에서 46.1%다. 논문의 **46.9% 초과 여부**는 체크포인트 선택 절차의 차이와 함께 보고한다. 12/07 피드백 이후 주 목표는 **X-Pool의 one-to-many 한계를 다루는 자체 개선을 통제된 조건에서 검증하는 것**이고, 공식 1K-A 개선은 남은 GPU 예산 안에서 가능할 때 보고한다. [Progress Report §3–4](ComputerVision_ProgressReport.pdf) · [X-Pool 논문](https://arxiv.org/abs/2203.15086)


## Twelve B · 홀수·짝수 프레임 검색 점수 평균

- [x] 내부 1K에서 기존 24장 대조군의 점수와 순위를 재현했다. B의 R@1은 44.6%로 동일 24장 대조군 44.9%보다 0.3%p 낮았다. [결과](results/twelve/20261213_120535_653168.json)
- [x] CPU 회귀 검사 75개를 통과했고 저장한 행렬로 두 묶음의 평균과 R@1/5/10을 재검증했다.

## Eleven · 추론 시 프레임 Attention 온도 비교

- [x] A 질의별 온도를 CPU에서 검증했다. 내부 R@1은 42.8%로 기존 43.7%보다 0.9%p 낮았다. [결과](results/eleven/query_20261213_120332_951269.json)

- [x] τ=1 동등성, 학습 모드 보존, 온도별 수식과 엔트로피, 기준 결과 불일치 시 중단을 검사했다. CUDA를 숨긴 `python -B -m unittest discover -s tests -v`에서 65개 통과, 종료 코드 0.
- [x] [고정 온도 비교](results/eleven/20261213_013419_393517.json)에서 τ=1, 0.5, 2의 내부 R@1은 각각 43.7%, 41.5%, 43.4%였다.
- [x] [후보별 적응형 규칙](results/eleven/adaptive_protocol.json)의 전체 후보 처리, 동점, 순열, 질의 독립성, 고정 온도 셀과의 일치 검사를 추가했다. 12월 13일 CPU 전체 회귀 검사 69개를 통과했다.
- [x] 동일한 내부 1K에서 적응형 온도 평가를 완료했다. R@1은 43.7%에서 42.3%로 낮아져 기존 τ=1을 유지한다. 추가 학습과 공식 평가는 진행하지 않았다. [평가 결과](results/eleven/adaptive_20261213_092542_554181.json)

## Ten · 직접 판정 없는 자동 실험

12월 12일 실행 범위를 내부 파일럿 결과 보고까지로 한정했다. [Ten 사전 규칙](results/ten/protocol.json)의 수치 기준은 그대로 보고하며, 본 학습 자동 진입은 해제했다. 새 영상 판정, 판정자 모집, AI 라벨 생성, 결과에 따른 가중치 탐색은 진행하지 않는다.

- [x] Teacher와 Student의 일치 조건을 구현하고 CPU에서 loss, gradient, 짧은 chunk, 재개 설정을 확인했다. 12월 12일 자동 실행에서 전체 61개 테스트가 통과했다.
- [x] Ninth 고정 capture에서 판정 파일 없이 동시 선택 62쌍과 teacher 선택 질량의 80.93%를 재현했다.
- [x] GPU 10회 smoke에서 320쌍 중 11쌍이 선택됐다. 최대 장치 메모리는 7,002 MiB였다.
- [x] 내부 1,000회 업데이트 후 R@1은 43.4%였다. CLIP 대비 −0.3%p, Eight 대비 0.0%p로 사전 기준을 충족하지 못해 파일럿에서 종료했다. [실측 결과](results/ten/pilot.json)
- [ ] 보류 중인 9K 두 seed 본 학습과 최종 평가는 별도 요청이 있을 때만 진행한다.

## Ninth · 고정 체크포인트 학습 신호 진단

- [x] eight 기준 브랜치 분기, 독립 진단 스크립트와 사전 프로토콜 작성.
- [x] CUDA를 숨긴 Windows/PyTorch 1.8.1 환경에서 ninth 전용 5개, 전체 회귀 테스트 54개 통과. 명령과 종료 코드를 저장했다.
- [x] 체크포인트, 캡션 은행, 학습 순서·노출 해시를 검증하고 CPU FP32로 32개 배치(1,024쌍)를 처리했다. 모든 점수는 유한했고 optimizer 업데이트는 0회였다.
- [x] CPU analyze를 완료했다. 선택 쌍은 전체 negative logit gradient 질량의 12.67%였고, 가중치 0.75의 전체 gradient 평균 상대 L2 변화는 2.89%였다.
- [x] 두 그룹 각각 40건의 블라인드 표본을 만들었다.
- [x] 블라인드 AI 예비 판정 80건 완료. 관련률은 teacher 26.5%, student-hard 미선택 23.5%였고, 관련 17쌍 제외 시 전체 gradient 평균 상대 L2는 3.56% 변했다. [AI 판정 결과](results/ninth_diagnosis/ai_blind_review_summary.json)
- [x] 독립 사람 블라인드 판정 80건을 검증하고 채점했다. 관련률은 teacher 선택 42.5%, student-hard 미선택 38.5%였고, 관련 32쌍 제외 시 전체 gradient 평균 상대 L2는 4.81% 변했다. [사람 판정 결과](results/ninth_diagnosis/human_blind_review_summary.json)
- [x] 실측 JSON과 README에 CPU 실행 조건, 소요 시간, 가중치별 민감도를 기록했다. [실측 요약](results/ninth_diagnosis/cpu_fp32_summary.json)
- [x] 사람 판정에서 teacher 선택군의 우위는 +4.0%p였다. 이 결과를 표본 진단으로 기록하고, 현재 teacher의 가중치 확대나 새 학습은 보류한다.

[실행 지침](README.md#ninth--gradient-level-diagnosis) · [사전 프로토콜](results/ninth_diagnosis/protocol.json)


## Eight · 내부 단기 검증 (12/11)

- [x] 고정 β=20 Inverted Softmax를 내부 1K에서 2-fold로 비교했다. R@1은 43.7% → 41.4%(−2.3%p)로 하락했다. 두 폴드가 모두 개선되어야 하는 기준을 통과하지 못했다. [결과](results/eight_20261211/hubness_probe.json)
- [x] Negative weighting의 CPU 검증과 실제 GPU 10-update smoke를 완료했다. 질의 320개 중 84개에서 negative 하나의 가중치를 줄였다. 장치 최대 VRAM은 6,927 MiB였다. 대조군과 학습 노출 및 셔플 해시가 일치했다. [결과](results/eight_20261211/negative_weighting_preflight.json)
- [x] Seed 24에서 1,000 updates(32,000쌍)를 완료했다. 대조군과 1,000개 LR 기록이 일치했다. 내부 R@1/5/10은 43.4/69.1/79.5%였고 R@1 차이는 −0.3%p(paired 95% CI [−0.8, +0.2]%p)였다. 사전 기준인 +1.0%p 및 95% CI 하한 > 0을 충족하지 못해 후속 seed는 진행하지 않는다. [사전 규칙](results/eight_20261211/protocol.json) · [결과](results/eight_20261211/negative_weighting_comparison.json)

## 남은 계획 — GPU 예산 기준 (12/08)

GPU 예산이 작아서 실험 수를 줄이고 판정 순서를 미리 고정한다. 같은 RTX 3060 Ti에서 내부 파일럿 1,000 updates는 `fifth_clip_s24` 45분 57초, `sixth_soft_s24` 48분 25초였다. GradCache-32의 9K 5 epoch는 두 seed 합계 43시간 16분이었다.

**예산 원칙**

- 남은 GPU로 할 수 있는 것은 **9K 후보 최대 1개**(두 seed 약 45시간)와 **내부 파일럿 최대 2개**(P1, P2, 각 약 1시간)다. 다른 loss·하이퍼파라미터 탐색은 하지 않는다.
- 9K는 파일럿 판정이 난 다음에만 시작한다. 두 seed는 **12/11까지 시작**할 수 있을 때만 진행한다. 12/12–12/13에 시작하면 seed 24만 학습하고 단일 seed 결과로 보고한다. 12/14 이후에는 새 9K를 시작하지 않는다.
- 이전 세 후보(SupCon C−A +0.4%p, DCL −0.9%p, 배치 64 −0.2%p)는 모두 +1.0%p 기준에 미달했다. 일정과 보고서는 **9K 없이 파일럿과 분석으로 마무리하는 경로를 기본**으로 짜고, 9K 결과는 생기면 추가한다.
- CPU 분석은 GPU 작업과 병행한다. 한 장의 GPU에서 실행을 겹치지 않는다.

**GPU 판정 순서 (사전 고정)**

1. **G0 · 약 30분.** Windows·PyTorch 1.8.1에서 테스트 → `features` → `audit` → 10-update smoke. Audit에서 off-diagonal target 질량이 0.05 이상인 t2v 행이 **2% 미만**이면 P1은 구성상 CLIP과 거의 같다. 이때만 학습 전에 τ를 {0.02, 0.03, 0.05, 0.07, 0.1} 중 그 비율이 **10% 이상**이 되는 가장 작은 값으로 한 번 바꾼다. 판단에는 학습 캡션만 쓰고 검증 결과는 보지 않는다(audit의 τ 격자 계산과 τ 지정 옵션은 코드 추가 필요).
2. **G1 · 약 1시간.** P1(α=0.4, τ 고정) 학습 → 내부 평가 → 점수 내보내기 → `fifth_clip_s24`와 paired 비교. 대조군 점수는 로컬 `outputs/batch_window_20261203_0100/`의 행렬을 재사용하되, `compare_pilot_scores.py` 입력 형식(`video_ids`, `queries`, `rank`)과 다르면 `export_pilot_scores.py fifth_clip_s24`로 다시 만든다(약 5분).
3. **D1 판정.** 주 지표는 내부 R@1 차이 Δ = P1 − CLIP(43.7%)이다.
   - **Δ ≥ +1.0%p**(R@1 44.7% 이상)이고 8GiB 정상 완주 → P1으로 9K seed 24 → 25.
   - **0 < Δ < +1.0%p** → 아래 P2를 한 번만 실행한다. 단, 1번 분석에서 attention 엔트로피와 모호도의 Spearman 상관이 양수(질의 bootstrap 95% CI 하한 > 0)일 때만이다. P2 − CLIP ≥ +1.0%p면 P2로 9K, 아니면 9K 없음.
   - **Δ ≤ 0** → GPU 학습을 끝낸다.
4. **P2 · 엔트로피 조절 α(P1 결과를 보기 전에 정의 고정).** P1과 다른 점은 질의별 α 하나다. 전체 배치 pooling에서 질의 i가 자기 영상의 12프레임에 준 attention의 정규화 엔트로피 `H_i = −Σ a log a / log 12`를 detach해서 쓴다. 배치 안 순위 `r_i = (rank(H_i) + 0.5) / B`로 `α_i = 2α·r_i`를 두어 평균 α를 0.4로 유지한다. 열(v2t)에는 그 영상과 짝인 캡션의 α를 쓴다. 엔트로피가 높은(장면 전반에 퍼진) 캡션일수록 다른 영상과 맞을 여지가 크다는 가설이다. 구현(pooling attention 노출, GradCache 경로 테스트)은 약 반나절이다.
5. **G-final · 약 20분.** 판정과 선택이 모두 끝난 뒤, 결정에 쓰지 않는 보조 평가로 `fifth_clip_s24`와 P1(실행했다면 P2)의 1,000-update 체크포인트를 공식 1K-A에서 **한 번씩** 평가한다. 8K 학습 영상은 1K-A와 겹치지 않으므로 같은 조건의 통제 비교를 공식 분할에서도 보고할 수 있다. 9K 결과가 없을 때 보고서의 공식 분할 근거가 된다. 명령은 `test.py --exp_name <실험> --msrvtt_train_file 9k --load_epoch 1 --batch_size 4 --eval_batch_size 4 --seed 24 --huggingface ...`이며 실행 전에 옵션을 확인한다.

**분석 우선순위** (1번 절의 항목에 표시)

- **필수 · CPU 약 반나절.** Out-of-fold temperature 보정과 ECE, 독립 문장 표현(TF-IDF) 기반 모호도 점수, `correct − confidence`의 모호도 기울기, soft − CLIP 차이의 모호도 3분위별 분해, attention 엔트로피–모호도 Spearman(P2 진입 조건).
- **권장 · 사람 판정 합계 2시간 이내.** 실패 질의 판정은 3분위당 **30개**(기존 계획 60개에서 축소)로 줄인다. Teacher audit 표본은 상위 50쌍과 무작위 50쌍만 텍스트로 판정한다.
- **선택 · 1시간 상한.** FIRE 라벨 매핑, DCL 하한 빈도 추정. 시간 안에 끝나지 않으면 보고서에서 범위 밖으로 명시한다.

**최종 보고서 구성 (초안)**

1. 재현과 8GiB 제약: 공식 46.9%, 배치 4 직접 학습 39.9%, GradCache-32 45.4/46.1%와 46.9%와의 격차 해석(0번).
2. One-to-many 진단: 근소한 점수 차 실패, 보정 후 모호도별 과신, 판정 표본(1번).
3. 자체 개선: 캡션 일치도 soft target(과 P2)의 설계 근거, 통제 파일럿, paired 통계, 모호도별 효과, 1K-A 보조 평가, 9K 결과(있으면)(3번).
4. 기존 방법의 음성 결과: SupCon, DCL, margin, 배치 64가 positive·negative를 어떻게 다루는지 한 표로 비교하고 실패 원인을 해석한다.
5. 한계: 단일 seed 파일럿, 1K-A 라벨 불완전성, 판정 표본 크기.

## 0. 공식 46.9%의 평가 조건

- [x] 공개 9K 학습 명령은 1K-A를 epoch당 10회 평가하고 최근 5회 평균 R@1(`R1-window`)이 개선되면 `model_best.pth`를 저장한다. 실제 9K split과 annotations에서 **180,000쌍**을 확인했다. 배치 32의 epoch당 5,625개 배치에 공개 평가 규칙 `np.linspace(0, 5624, 11, dtype=int)[1:]`을 적용하면 첫 인덱스는 **562**이고, epoch 5의 그 지점은 `4 × 5,625 + 563 = 23,063`회 업데이트에 해당한다. 46.9%를 재현한 배포 체크포인트의 `iter=5-562`와 optimizer **23,063회**가 이 시점과 정확히 일치한다. 공개 선택 규칙과 일치하는 저장 시점이며, 나머지 9개 평가 점수를 포함한 실제 선택 이력은 미확인이다. [공식 평가 명령](https://github.com/layer6ai-labs/xpool#evaluation) · [upstream 기본 설정](https://github.com/layer6ai-labs/xpool/blob/main/config/all_config.py) · [선택 규칙](https://github.com/layer6ai-labs/xpool/blob/main/trainer/trainer.py)
- [x] 보존된 GradCache-32 seed 24·25의 epoch 1–4를 1K-A에서 배치 4로 평가했다. epoch 5의 기존 점수는 체크포인트 해시를 확인한 뒤 재사용했다.

| Seed | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 · 주 결과 | 사후 최고 · 참고 | 최고 − 최종 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 43.8% | 45.5% | 45.6% | 45.6% | 45.4% | 45.6% (3·4) | +0.2%p |
| 25 | 44.2% | 43.8% | 45.6% | 45.6% | 46.1% | 46.1% (5) | 0.0%p |

우리 두 실행에서 epoch 종료점 가운데 최고를 골랐을 때 상승폭은 **0.0–0.2%p**이고, 두 최종 점수의 차이는 **0.7%p**다. 공식 46.9%는 공개 1K-A 선택 규칙의 평가 시점과 일치하는 단일 체크포인트 결과다. 우리 최종 결과와의 **0.8–1.5%p** 격차에서 seed, 학습 조건, 체크포인트 선택의 영향은 각각 추정할 수 없다. 후보 배치와 제출 체크포인트는 내부 검증과 사전 규칙으로 고정한다. [epoch별 참고 평가와 해시](results/gradcache64_20261207/run_summary.json)

## 1. 기존 체크포인트로 one-to-many 분석

**가설.** 단일 정답으로 temperature를 보정한 뒤에도, 모호도가 높을수록 `correct − top-1 confidence`가 작아진다. 저모호 질의에서는 이 값이 양수(과소신뢰), 고모호 질의에서는 음수(과신)일 것으로 예측한다. 같은 예측에 다중 정답 판정을 적용하면 고모호 질의의 과신이 줄고, 기울기는 0에 가까워질 것으로 예측한다.

**`seventh`에서 우선할 평가.** `sixth`의 D1 판정으로 GPU 학습을 종료했다. `fifth_clip_s24`와 `sixth_soft_s24`의 저장 순위를 고정하고 같은 질의에 단일·다중 정답 기준을 적용한다. 관심 지표는 다중 정답 Hit@1의 soft − CLIP 차이, 단일 정답에서 다중 정답으로 바꿀 때 이 차이의 변화, `correct − confidence`와 모호도의 관계다. [판정 준비와 실행 방법](README.md#seventh--다중-정답-평가)

- [x] `fourth`의 1,000개 질의를 짝지어 재표집했다(100,000회, seed 24). R@1 C−A는 **+0.4%p**, 95% percentile bootstrap CI **[−0.7, +1.5]%p**, exact McNemar **p=0.608**였다. B−A는 **+0.2%p**, **[−0.9, +1.3]%p**였다. 이 구간은 고정된 두 체크포인트에서 질의 간 변동을 나타낸다. Seed 간 변동과 DCL의 차이는 각각 별도로 평가한다. 사전 +1.0%p는 GPU 예산 배분을 위한 실용적 기준이며 효과의 유무는 별도로 해석한다. [질의별 순위](results/fourth_caption_batch_20261202)
- [x] 무작위 배치 CLIP(A)의 실패 563개 중 정답과 1위 영상의 cosine 차이가 0.01 이하인 경우가 148개, 0.02 이하인 경우가 285개였다. 작은 점수 차이를 보인 질의는 모호성 사례 분석의 출발점으로 쓴다. [A의 질의별 기록](results/fourth_caption_batch_20261202/A_queries.csv)
- [x] `fifth_clip_s24`, `fifth_dcl_s24`의 **1,000×1,000 cosine 행렬**, logit scale, 정답 순위, top-1 ID와 점수 차이를 로컬 `outputs/batch_window_20261203_0100/`에 저장했다. 두 군의 질의·gallery 순서가 같고 기존 R@1/5/10이 재현됐다. DCL은 R@1에서 5개 질의를 얻고 14개를 잃었다. 차이는 **−0.9%p**, paired percentile bootstrap 95% CI **[−1.8, −0.1]%p**(100,000회, seed 24), exact McNemar **p=0.064**였다. 두 통계량은 이 고정된 체크포인트의 질의 비교에 해당한다. 배치 32 대조군에는 저장한 CLIP 행렬을 재사용한다.
- [x] **[필수]** 고정 seed 24에서 500개씩 두 fold로 나누고 반대 fold에서 맞춘 temperature로 1,000개의 out-of-fold confidence를 산출했다. 원래 scale과 보정 후 ECE 및 bin 통계를 [분석 기록](results/sixth_soft_target_20261208/internal_calibration.json)에 저장했다.
- [ ] **[필수]** 원래 scale과 보정 후 reliability diagram을 제출용 그림으로 정리한다.
- [ ] **[필수]** 주 분석은 질의별 `correct − confidence`를 **연속형 모호도 점수**에 회귀하고 기울기의 질의 단위 bootstrap 95% CI를 구한다. 다중 정답 라벨이 있는 공통 질의에서는 같은 confidence를 유지한 채 단일·다중 정답 기울기 차이와 CI를 구한다. 층화 표본은 추출 방식과 표본 수를 공개하고 bootstrap에서 층화를 반영한다. 모호도 3분위의 signed gap은 부호 전환을 보여주는 그림으로 사용하고, 구간별 ECE와 엔트로피의 Spearman 상관은 보조로 보고한다.
- [x] **[필수]** 질의에 사용한 자신의 캡션을 제외한 뒤, TF-IDF cosine 0.30 이상인 캡션을 하나 이상 가진 다른 gallery 영상의 수를 모호도 점수로 저장했다.
- [x] **[`seventh` 준비]** 내부 실패 질의를 모호도 3분위에서 30개씩 고정 추출했다. 후보 중복을 제거해 90개 질의의 112개 블라인드 프레임 판정 항목을 로컬에 만들었다.
- [x] **[`seventh` 예비 평가]** 단일 AI의 블라인드 판정으로 65개 공통 질의를 채점했다. 다중 정답 Hit@1은 CLIP 67.7%, soft target 61.5%였고 차이는 −6.2%p(층화 paired 95% CI [−13.8, +1.5]%p)였다. 고모호 구간은 두 모델 모두 75.0%였다. 사람 판정용 `labels.csv`는 보존했다. [예비 평가](results/seventh_one_to_many_20261210/ai_paired_hit_at_1.json)
- [ ] **[권장]** 내부 다중 정답 **Hit@1**은 공식 정답 영상에 1위를 준 경우를 적중으로 처리하고, 오답인 경우의 1위 영상만 추가 판정한다. 같은 질의에서 여러 모델이 반환한 1위 영상의 합집합을 만들어 질의–영상 쌍별로 한 번만 판정한다. 모호도 3분위별로 고정 seed를 사용해 실패 질의를 최대 30개씩 뽑고(12/08 예산 조정, 기존 60개), 분석 범위와 각 층의 판정 coverage를 보고한다.
- [ ] **[권장]** [기존 프레임 렌더러](render_analysis_frames.py)를 활용해 **질의 문장과 후보 영상 프레임**이 담긴 판정용 시트를 만든다. 후보 캡션, 모델 이름, 모호도와 모델별 순위를 가리고 표시 순서를 섞는다. 영상의 주요 내용이 질의와 부합하는지라는 판정 기준을 먼저 고정한다. `관련`·`비관련`·`판정 불가`를 기록하고, 판정 불가는 coverage에 함께 공개한다.
- [x] **[필수]** 같은 내부 질의에서 soft − CLIP의 R@1 차이는 저·중·고모호 구간에서 −2.99 / +0.90 / −2.10%p였다. `fifth_clip_s24`의 attention 엔트로피–모호도 Spearman ρ는 +0.123, 질의 bootstrap 95% CI는 [0.062, 0.185]였다. [상관 분석](results/sixth_soft_target_20261208/attention_ambiguity.json)
- [x] **공식 1K-A FIRE 보조 평가.** FIRE의 참고 CSV와 로컬 1K-A에서 질의–정답 1,000쌍과 gallery 순서를 확인했다. FIRE 사람 판정이 있는 top-1은 CLIP 899개, soft target 901개였다. 공식 정답을 포함해 두 모델 모두 확정 가능한 880개에서 다중 정답 Correct@1은 **69.4% 대 68.5%**였다. 차이는 **−0.91%p**, paired 95% CI는 **[−2.61, +0.80]%p**였다. 공식 R@1은 전체에서 **41.3% 대 40.4%**로 재현했다. [집계 결과](results/seventh_fire_1ka_20261210/fire_comparison.json) · [FIRE 논문과 공개 데이터](https://aclanthology.org/2023.findings-eacl.3/)
- [x] **12장·24장 추론 비교.** 내부 CLIP 파일럿에서 24장은 +1.2%p였고, 공식 1K-A의 GradCache-32 5 epoch 두 seed에서는 각각 +0.4와 −0.4%p였다. 평균 R@1은 45.75%로 같았다. [내부 비교](results/frame_teacher_20261210/internal_frame_comparison.json) · [공식 비교](results/frame_teacher_20261210/official_frame_comparison.json)

### 보고서의 손실 함수 해석

- [ ] **[필수]** CLIP은 one-hot target, SupCon은 동일 video ID의 positive에 균등한 target, soft target은 one-hot과 frozen 캡션 teacher 분포의 혼합 target, margin은 positive logit 이동, Chuang DCL은 negative 질량 추정의 보정으로 설명한다. CPC의 최적 log critic `log p(v|t) − log p(v) + c(t)`은 조건부 분포에서 positive 하나, 주변 분포에서 독립 noise를 뽑고 critic을 자유롭게 최적화한다는 가정에 따른다. 관측된 캡션–영상 쌍의 분포와 사람의 관련성 판단은 각각 정의한다. 평가에서 관련된 다른 영상이 1위여도 공식 R@1은 주어진 정답 ID를 기준으로 채점한다. [CPC §2.3](https://arxiv.org/abs/1807.03748)
- [x] `fifth`는 **Chuang et al.의 Debiased Contrastive Learning**을 구현했다. Positive 지수 항을 `P`, off-diagonal 지수 합을 `U`, 유효 배치를 `B`, prior를 `τ+`라 두면 하한이 비활성일 때 분모는 `[U + (1 − Bτ+)P] / (1 − τ+)`다. `B=32, τ+=0.01`의 positive 계수는 **0.68**이다. `τ+=1/B`에서 하한이 비활성이면 Yeh의 Decoupled Contrastive Learning과 상수 차이로 일치한다. [구현](modules/loss.py) · [Chuang et al.](https://arxiv.org/abs/2007.00224) · [Yeh et al.](https://arxiv.org/abs/2110.06848)
- [x] 최종 scale **99.93**(`T≈0.0100`)을 넣어 현재 코드의 하한과 gradient를 **PyTorch FP32 CPU**에서 재계산했다. Positive가 최대 logit인 하한 적용 사례에서 `31·exp(−scale−offset)`은 positive cosine 0.04에서 **4.34×10⁻⁴⁴**, 0.05·0.10·0.25에서 **0**이었다. 이 테스트의 0.05 이상 사례에서 해당 anchor의 loss와 gradient는 모두 0이었다. 실제 하한 작동 빈도와 학습 중 cosine 범위는 기존 로그만으로 판단할 수 없다.
- [ ] **[선택 · 1시간 상한]** 저장한 내부 검증 cosine 행렬에서 정답 쌍 32개를 비복원 추출해 같은 텍스트·영상 ID의 32×32 부분행렬을 만든다. 샘플링을 반복해 방향별로 `p_pos ≥ 1/(1 + 31·0.01) ≈ 0.763`인 비율과 FP32 하한이 선택된 비율을 계산한다. **최종 체크포인트의 eval 모드(dropout 비활성)에서 계산한 상한 쪽 추정치**로 표시한다. 이 조건에서 학습 중보다 confidence가 높아지면 하한 빈도도 높게 추정될 수 있다. 학습 중 빈도를 확인하려면 학습 모드의 배치별 logit이 필요하다.

## 2. 공식 벤치마크 개선 — GradCache + CLIP 배치 비교

- [x] 배치 **48 / 64**, chunk 4가 각각 10-step GPU smoke를 통과했다. feature 재계산 검사, 유한한 loss, 체크포인트 저장을 확인했다. 최대 장치 VRAM은 **6,637 / 6,635 MiB**, PyTorch peak allocated는 **4,340.560 / 4,345.223 MiB**였다. 실제 파일럿에서 정상 구간의 초당 학습 쌍 수와 장시간 VRAM을 비교한다.
- [x] 배치 32의 기존 `fifth_clip_s24`를 재사용하고, 48·64를 **같은 순서의 32,000쌍**으로 학습했다. 32·48·64의 업데이트 수는 **1,000·667·500회**다. 배치 48의 마지막 업데이트는 32쌍이었다. 초기화, 샘플별 증강, CLIP loss, peak LR, warmup 비율 10%와 cosine을 공유했다.
- [x] **8GiB에서 안정적으로 실행되는 가장 큰 배치**를 우선하고, 32 대비 R@1 paired 95% CI의 상한이 0보다 낮거나 메모리 검증에 실패하면 한 단계 내리는 규칙을 적용했다. 같은 LR로 9K를 5 epoch씩 돌릴 때 32·48·64의 업데이트 수는 각각 **28,125·18,750·14,065회**다. 업데이트 수와 warmup 길이는 배치 크기와 함께 달라진다.
- [x] 배치 64의 seed 24·25가 각각 5 epoch·14,065 updates를 완료했다. 마지막 체크포인트를 1K-A에서 평가하고 같은 seed의 배치 32와 비교했다.

실행기는 `batch_pilot.py`의 `audit`, `smoke --arm b48|b64`, `train --arm b48|b64 --hours <시간>`을 사용한다. `train`은 같은 군의 체크포인트에서 재개한다. `export_pilot_scores.py`로 완료된 체크포인트의 내부 평가 행렬을 저장한다. CPU audit에서 세 배치의 32,000쌍 노출·순서 해시가 일치했고 회귀 테스트 31개가 통과했다.

**12/03 파일럿 판정.** R@1은 배치 32·48·64에서 각각 43.7%·43.9%·43.5%였다. 64−32는 −0.2%p(질의별 paired 95% CI [−1.3, +0.9]%p)였고, 배치 64는 최대 장치 VRAM 7,007 MiB로 완주했다. 사전 규칙에 따라 **GradCache-64, chunk 4, CLIP**을 9K 후보로 고정했다.

**12/07 본 학습 판정.** 배치 64의 R@1은 seed 24에서 **45.2%(−0.2%p)**, seed 25에서 **46.1%(0.0%p)**였다. R@10은 두 seed에서 **+0.5%p**였고, 최대 장치 VRAM은 **7,459 MiB**였다. 8GiB에서 학습 가능함을 확인했고 주 지표 개선은 관측되지 않아 **배치 32를 기준으로 유지**한다. [최종 결과와 로그](results/gradcache64_20261207)

## 3. 캡션 일치도 soft target 파일럿 · `sixth`

12/07 중간 보고 피드백에서 GradCache는 원래 학습 조건의 복원이며, 최종 보고서에는 X-Pool의 고유 한계(one-to-many 등)를 다루는 자체 개선과 검증이 필요하다는 의견을 받았다. 이에 soft target을 여유 시 항목에서 **다음 실험**으로 올린다.

**가설.** 무작위 배치의 다른 영상이 질의 캡션에 정답만큼 맞는 경우가 있는데, CLIP loss는 이를 완전한 negative로 민다. 영상을 보지 않는 frozen 캡션 teacher로 그런 후보에 target 일부를 주면 GradCache-32 + CLIP보다 내부 R@1이 오른다. 설계·수식·실행 명령은 [README](README.md#sixth-pilot--캡션-일치도-soft-target), 사전 고정값과 판정 기준은 [프로토콜](results/sixth_soft_target_20261208/protocol.json)에 기록했다.

**사전 고정.** 관련도는 frozen CLIP 텍스트 특징으로 계산한 질의 캡션과 후보 영상의 다른 캡션들(자기 캡션 제외) 사이 평균 cosine이다. 행·열 양방향에 `(1 − α)·one-hot + α·softmax(rel/τ)`를 적용하고 `α=0.4`, `τ=0.01`로 고정한다. 캡션 은행은 내부 학습 영상 8,000개로 제한한다. 주 지표는 1,000번째 업데이트의 내부 R@1, 진입 기준은 soft − CLIP ≥ +1.0%p와 8GiB 정상 완주다. 검증 결과를 본 뒤에는 α·τ를 바꾸지 않는다. 학습 전에 허용하는 변경은 [G0](#남은-계획--gpu-예산-기준-1208)의 τ 교체 규칙 하나다.

- [x] `--loss soft_target` 옵션, 캡션 은행 생성·검증(`modules/soft_target.py`), 학습 데이터 로더 연결, `sixth_pilot.py`(features·audit·smoke·train·eval), `run_training_session.py --loss soft_target --soft-target-features`, 질의 단위 비교 스크립트(`compare_pilot_scores.py`)를 구현했다.
- [x] CPU 테스트 16개를 추가했다. `α=0`에서 CLIP과 loss·gradient가 비트 단위로 일치하고, 수동 cross-entropy와 loss·gradient가 일치하며, 청크 경계를 넘는 같은 영상과 짧은 마지막 chunk에서 full-batch와 GradCache gradient가 일치하는지 확인한다. Leave-one-out 관련도, 은행의 분할 검증(검증 영상 포함 시 거부), stub CLIP으로 9K 은행 생성, 재개 설정 검사, 명령 전달도 포함한다. 2026-12-08 Linux·Python 3.13·PyTorch 2.15 CPU에서 기존 31개와 함께 **47개 통과**(체크포인트 로딩은 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`). **Windows·PyTorch 1.8.1 환경에서 재실행이 필요하다.**
- [x] CPU audit에서 soft 군의 32,000쌍 노출 해시와 1,000배치 순서 해시가 `fifth_clip_s24`(`1393b484…`)와 일치했다. 중복 영상 행은 98/32,000으로 기존 기록과 같다.
- [x] Windows·PyTorch 1.8.1 CPU 테스트 47개와 G0 변경 후 soft-target 관련 테스트 16개를 통과했다.
- [x] 영상 8,000개의 캡션 160,000개로 은행을 만들었다. 가중치 SHA-256이 기존 CLIP과 일치했고 teacher logit scale은 100.0이었다.
- [x] 학습 배치 32,000행의 teacher 통계를 기록했다. τ=0.01에서 비대각 질량이 0.05 이상인 t2v 행이 45.77%여서 초기 τ를 유지했다.
- [x] RTX 3060 Ti에서 10-update smoke를 완료했다. GradCache 재계산 검사, 유한한 loss, 체크포인트와 최대 장치 VRAM 6,790 MiB를 확인했다.
- [x] 1,000 updates 학습과 내부 평가를 완료했다. 1,000회의 학습률 기록이 대조군과 일치했다. 내부 R@1은 42.3%로 대조군 43.7%보다 1.4%p 낮았다. 질의 단위 paired 95% CI는 [−3.2, +0.4]%p였다.
- [x] D1에서 Δ ≤ 0으로 판정해 P2와 9K 학습을 시작하지 않았다. 1K-A 보조 평가의 R@1은 CLIP 41.3%, soft target 40.4%였다.
- [x] 결과와 한계를 [실행 기록](results/sixth_soft_target_20261208/run_summary.json)과 README에 기록했다.
- [x] **Teacher 후보 영상 예비 점검.** 상위 50개와 무작위 50개를 블라인드 AI 판정했다. 상위군 12개는 비관련, 12개는 판정 불가였다. 상위군의 판정 가능 사례에서 최대 프레임 CLIP cosine의 AUC는 0.702, 기존 캡션 관련도는 0.798이었다. 주어진 표본에서 영상 점수의 개선 근거가 약했다. [예비 판정](results/frame_teacher_20261210/teacher_frame_audit.json) · [영상 점수 비교](results/frame_teacher_20261210/teacher_video_probe.json)
- [ ] Teacher audit 표본의 관련성 판정과 내부 multi-label Hit@1을 완료한다. 사람 판정 범위는 1번을 따른다.

**후속 후보.** X-Pool의 text-conditioned attention 엔트로피로 질의별 α를 조절하는 조건은 [P2](#남은-계획--gpu-예산-기준-1208)로 정의를 고정했다. P1과 섞지 않고 별도 파일럿으로 비교한다.

## 일정

12/08부터는 [남은 계획](#남은-계획--gpu-예산-기준-1208)의 순서 **G0 → G1(P1) → D1 → (P2) → (9K) → G-final**을 따른다. 한 장의 GPU에서 실행을 겹치지 않는다. 시간이 끝나면 체크포인트를 저장하고 다음 GPU 사용 시간에 같은 조건으로 재개한다. CPU 분석은 GPU 작업과 병행한다.

| 기간 | 완료 목표 |
| --- | --- |
| 12/02 | 보존된 배치 32 체크포인트의 epoch별 참고 평가 |
| 12/03 | 배치 48/64 smoke, 내부 배치 파일럿, `fifth` 체크포인트 행렬 저장. 다음 날 학습 설정 고정 |
| 12/04 | 선택된 큰 배치의 9K seed 24 시작. 저장 행렬로 paired 분석, 엔트로피, ECE, 모호도와 FIRE 매핑을 CPU에서 병행 |
| 12/07 완료 | 배치 64의 두 seed 학습과 마지막 체크포인트 평가 완료 |
| 12/08 | G0(테스트·캡션 은행·audit·smoke)와 G1(P1 파일럿·paired 비교), D1 판정. CPU: 필수 분석 시작 |
| 12/09 | D1에 따라 9K seed 24 시작, 또는 P2 구현·파일럿. CPU: 필수 분석 완료, 엔트로피–모호도 상관 |
| 12/10–12/11 | 9K 진행 또는 GPU 종료. 사람 판정(2시간 이내), FIRE(1시간 상한). 두 seed 9K 시작 마감 12/11 |
| 12/12–12/14 | 9K seed 25 또는 마무리, G-final 1K-A 보조 평가. 보고서 초안(구성 1–5) |
| 12/15–12/17 | 최종 평가·표·그림 정리, 보고서 완성. GPU는 재개·재시도 여유로만 쓴다 |
| 12/18 | 자체 개선의 통제 검증과 one-to-many 분석을 포함한 최종 보고서 제출 |

## 완료한 실험 기록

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

## Third 실험 기록

01번의 두 seed 실험과 후속 파일럿을 완료했다. [공통 연구 지침](AGENTS.md) · [기존 실행 및 평가 프로토콜](README.md#third-experiment-supcon)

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

## 관련 연구

### 03. Boosting Contrastive Self-Supervised Learning With False Negative Cancellation

WACV 2022 · 자기지도학습

의미적으로 잘못 분류된 Negative를 탐지하고 처리하는 실용적인 방법.

구현을 보류한다. 관련 후보를 찾아 negative를 제거하거나 끌어당기는 방식은 보고서에서 비교한다.

[논문 읽기](https://openaccess.thecvf.com/content/WACV2022/html/Huynh_Boosting_Contrastive_Self-Supervised_Learning_With_False_Negative_Cancellation_WACV_2022_paper.html)

### 04. Bayesian Negative Sampling for Recommendation

ICDE 2023 · 추천 시스템

Bayes' Theorem을 활용한 실제 Negative 확률 추정. 다른 도메인의 방법론을 이식한다는 연구 방향에 부합한다.

구현을 보류한다. 적용하려면 현재 in-batch 후보와 추천 시스템의 negative sampling 사이의 대응을 별도로 설계해야 한다.

[논문 읽기](https://www.computer.org/csdl/proceedings-article/icde/2023/222700a749/1PByQ69EYmI)

### 05. Improved Probabilistic Image-Text Representations (PCME++)

ICLR 2024 · 확률적 임베딩

임베딩을 확률분포로 확장하고 적은 연산량으로 확률적 거리를 계산하는 방법.

확률 임베딩과 plausible-match 평가를 관련 연구로 다룬다. 이번 제출에서는 분산 head, 거리 함수 및 GradCache 캐시 확장을 후속 과제로 둔다.

[논문 읽기](https://arxiv.org/abs/2305.18171)
