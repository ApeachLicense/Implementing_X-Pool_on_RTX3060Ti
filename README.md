# Implementing X-Pool on an RTX 3060 Ti

[English](README_EN.md)

Computer Vision 수업의 Term Project(Assignment 2)를 수행하기 위한 저장소입니다. Text-to-video retrieval 모델인 [X-Pool](https://arxiv.org/abs/2203.15086)(CVPR 2022)을 VRAM 8 GiB의 RTX 3060 Ti 한 장에서 재현하고, 성능을 끌어올리기 위한 실험을 진행했습니다. 실험 단계마다 브랜치를 나누어 코드와 결과 기록을 남겼습니다.

## 보고서

- [Proposal](ComputerVision_Proposal.pdf): 주제 선정, X-Pool 리뷰, 공식 체크포인트 재현(R@1 46.9%)과 배치 4 직접 학습(39.9%)
- [Progress Report](ComputerVision_ProgressReport.pdf): GradCache를 X-Pool의 텍스트 조건부 풀링에 맞게 적용해 8 GiB에서 유효 배치 32로 학습
- [Final Report](ComputerVision_FinalReport.pdf): One-to-many 문제를 중심으로 한 3~12차 실험, 진단, X-Pool 이후 연구와의 비교

## 핵심 결과

MSR-VTT 1K-A, text-to-video. 모든 직접 학습 결과는 학습 중 테스트셋 평가 없이 5번째 epoch 체크포인트를 한 번만 평가한 값입니다.

| 조건 | 유효 배치 | R@1 (seed 24 / 25) |
| --- | ---: | ---: |
| 공식 X-Pool 가중치 (참고) | 32 | 46.9% |
| 배치 4 직접 학습 | 4 | 39.9% |
| Gradient accumulation (누적-32) | 32 | 43.1% / 44.0% |
| **GradCache-32 (최종 기준 설정)** | 32 | **45.4% / 46.1%** |

GradCache-32는 같은 업데이트 조건의 누적-32보다 R@1이 평균 2.2%p 높았고, 공식 가중치와의 격차를 7.0%p에서 0.8~1.5%p로 줄였습니다. 이후 one-to-many 문제를 겨냥한 손실 함수, 배치 구성·크기, 평가 기준, 추론 설정의 변경을 통제된 조건에서 시험했지만, 같은 조건의 대조군을 유의하게 넘은 방법은 없었습니다. 자세한 원인 분석과 후속 연구 비교는 Final Report 7절에 있습니다. 배치 4 대비 GradCache-32의 질의별 비교와 정성 결과(Figure 13)는 [`results/qualitative_20261217/`](results/qualitative_20261217/)에 있습니다.

## 브랜치별 실험

| 브랜치 | 실험 | 결과 |
| --- | --- | --- |
| [`main`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/main) | 기준선 재현과 GradCache-32가 적용된 기본 브랜치 | 아래 "main 브랜치" 참고 |
| [`proposal`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/proposal) | 공식 체크포인트 평가, 배치 4 직접 학습 | 46.9% 재현, 배치 4 39.9% |
| [`first_experiment`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/first_experiment) | GradCache의 gradient 동등성, 연산 시간, feature drift 사전 검증 | 전체 배치 대비 상대 오차 ≤1.3×10⁻³ (누적 방식 0.84~1.04) |
| [`second-experiment`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/second-experiment) | GradCache-32와 누적-32 비교 (두 seed, 9K 본 학습) | R@1 +2.2%p, 기준 설정으로 채택 |
| [`progress`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/progress) | Progress Report 시점의 코드와 보고서 | – |
| [`third`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/third) | 같은 video ID의 캡션을 정답으로 추가하는 Supervised Contrastive Loss | 1K-A −0.25%p, 보류 |
| [`fourth`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/fourth) | 같은 영상의 캡션이 함께 들어가는 배치 구성 + SupCon (파일럿) | 내부 검증 +0.4%p, 보류 |
| [`fifth`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/fifth) | Debiased Contrastive Learning, GradCache 유효 배치 64 | DCL −0.9%p; 배치 64는 1K-A −0.2 / 0.0%p로 32 유지 |
| [`sixth`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/sixth) | 캡션 일치도 기반 soft target | 내부 검증 −1.4%p, GPU 학습 종료 |
| [`seventh`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/seventh) | FIRE 기반 다중 정답 평가, 추론 프레임 수 비교, teacher 후보 점검 | 단일 정답 R@1이 성능을 약 23~24%p 과소평가; 24프레임은 R@1 변화 없음 |
| [`eight`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/eight) | Inverted Softmax hubness 보정, teacher 기반 negative weighting | −2.3%p, −0.3%p |
| [`ninth`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/ninth) | Negative weighting의 gradient 진단과 사람 블라인드 판정 | 전체 gradient 변화 2.9%; teacher 후보 관련률 42.5% |
| [`twelve`](https://github.com/ApeachLicense/Implementing_X-Pool_on_RTX3060Ti/tree/twelve) | ten(teacher–모델 일치 weighting), eleven(attention 온도), twelve(프레임 분할 평균) | −0.3%p, −0.3~−2.2%p, −0.3%p |

파일럿은 seed 24, 내부 8K/1K 분할, 1,000 updates 조건이며 같은 조건의 CLIP loss 대조군(R@1 43.7%)과 비교했습니다. 각 브랜치의 `README.md`, `TODO.md`, `results/`에 실험 설계, 판정 기준, 원본 기록이 있습니다.

## main 브랜치

이 브랜치에는 RTX 3060 Ti 8GiB에서 X-Pool의 공식 평가 재현, 시간 제한 학습과 재개, GradCache 배치 32 학습을 검증한 코드와 기록이 있습니다.

**8GiB 환경의 배치 32 학습은 GradCache chunk 4를 기준으로 사용합니다.** MSR-VTT 9K의 두 seed에서 각각 5 epochs를 완료했고, 업데이트 수와 학습률을 맞춘 누적-32 대비 1K-A R@1이 평균 **2.2%p** 높았습니다. [GradCache 비교 결과](https://github.com/ApeachLicense/X_Pool_Experiment/blob/second-experiment/from_now_on_report.md)

**공식 체크포인트의 Recall@1 46.9%를 재현했고, 배치 4로 총 225,000 step의 학습 스케줄을 완료했습니다. 직접 학습한 최종 모델의 Recall@1은 39.9%입니다.** 두 결과는 학습 조건이 다르므로 구분해서 사용해야 합니다.

후속 비교에서는 공식 모델, 기존 epoch 1·2·3·4·5, 초기 6시간 snapshot을 모두 평가했습니다. 이 1K-A 테스트셋에서 자체 모델의 가장 높은 R@1은 **epoch 4의 40.3%**였습니다. 공식 모델만 맞힌 질의 117개 중 100개는 epoch 4에서 정답이 2–5위로 밀렸습니다. [체크포인트 비교](results/checkpoint_analysis_20261109/metrics_summary.csv)와 [실패·회복 사례 7건](results/checkpoint_analysis_20261109/casebook.md)에 결과를 정리했습니다. 이 비교는 독립 검증셋에서 모델을 선택한 결과가 아닙니다.

별도의 **학습 8K·내부 검증 1K**에서 positive cosine margin 0.02를 시험했습니다. 두 seed, 조건당 3,000 updates의 고정 예산에서 원래 loss의 평균 R@1은 **40.40%**, margin은 **39.65%**로 차이는 **−0.75%p**였습니다. 이 설정은 사전에 정한 선별 기준을 통과하지 못해 채택을 보류했습니다. 공식 1K-A와 다른 분할의 결과입니다. [margin 파일럿 결과](results/margin_pilot_20261109/README.md)에 통제 조건·전체 기록·재현 절차를 정리했습니다.

| MSR-VTT 1K-A, text-to-video | R@1 | R@5 | R@10 |
| --- | ---: | ---: | ---: |
| 공식 9K 체크포인트 평가 | 46.9% | 72.8% | 82.2% |
| 직접 학습한 배치 4, epoch 4 | 40.3% | 68.0% | 77.7% |
| 직접 학습한 배치 4 최종 모델 | 39.9% | 67.7% | 77.7% |

기존 9K 배치 4 학습의 누적 시간은 약 **21시간 55분**, 장치 전체 VRAM 최대 사용량은 **6.59GiB**였으며 메모리 오류는 관측되지 않았습니다. 별도 margin 파일럿의 학습·검증 프로세스 시간 합은 약 **1시간 51분**입니다.

- [상세 실험 보고서와 다음 실험 계획](report.md)
- [체크포인트·질의별 후속 분석](results/checkpoint_analysis_20261109/README.md)
- [Margin 0.02 대조 실험](results/margin_pilot_20261109/README.md)
- [최종 결과 JSON](results/msrvtt9k_split_training/completion_summary.json)
- [최종 체크포인트 검증 기록](results/msrvtt9k_split_training/checkpoint_verification.json)
- [분할 실행 설명](RESUME_TRAINING.md)
- [전체 공개 기록 목록과 SHA-256](results/artifact_manifest.json)

### 코드 출처

기반 코드는 [layer6ai-labs/xpool](https://github.com/layer6ai-labs/xpool)의 커밋 [`bc88718199007d395136adc99a3e69adbee874a0`](https://github.com/layer6ai-labs/xpool/tree/bc88718199007d395136adc99a3e69adbee874a0)입니다. 원 논문은 **X-Pool: Cross-Modal Language-Video Attention for Text-Video Retrieval, CVPR 2022**입니다. 저자, 논문 인용 형식과 원본 사용법은 [원본 README](README_UPSTREAM.md)에 보존했습니다. 이 저장소는 해당 구현을 바탕으로 수행한 별도 실험 기록입니다.

추가 코드는 시간 제한, 측정, 부분 epoch 재개, 셔플·난수 상태 저장과 회귀 테스트를 제공합니다. 모델 구조는 유지했고, 별도 entry point에서 margin loss 대조 실험을 수행했습니다. 이 파일럿에서는 R@1 개선을 확인하지 못했습니다.

### 준비

측정 환경은 Windows, Python 3.9.18, PyTorch 1.8.1+cu111입니다. 다른 라이브러리는 [requirements-local.txt](requirements-local.txt)에 정리했습니다.

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
```

MSR-VTT 영상은 `data/MSRVTT/vids/`에 별도로 준비해야 합니다. 사용한 압축 영상의 출처는 [Oxford MSRVTT.zip](https://www.robots.ox.ac.uk/~maxbain/frozen-in-time/data/MSRVTT.zip)이며, 원본 저장소의 9K 학습 split과 1K-A 평가 split을 사용했습니다. CLIP 모델·토크나이저는 `openai/clip-vit-base-patch32`를 사용하며, 최초 실행 전에 Hugging Face에서 다운로드할 수 있어야 합니다. 당시 모델 revision과 해시는 [CLIP manifest](results/dataset_manifests/clip_manifest.json)에 있습니다.

공식 평가에는 [공식 9K 체크포인트](https://drive.google.com/file/d/1M2Y41B3a3AxzSJn-n-Xh0Edds97NU1ND/view)를 `outputs/msrvtt9k/model_best.pth`에 배치한 뒤 아래 명령을 사용합니다.

```powershell
.\.venv\Scripts\python.exe evaluate_local.py
```

### 8GiB에서 GradCache-32 학습

PowerShell에서 새 실험 이름을 지정해 시작합니다.

```powershell
.\.venv\Scripts\python.exe run_training_session.py --hours 7 --exp-name msrvtt9k_gradcache32_s24 --batch-size 32 --grad-cache-chunk-size 4 --seed 24
```

같은 실험 이름과 설정으로 다시 실행하면 `checkpoint-last.pth`에서 이어갑니다. 실행 전에 `--dry-run`으로 데이터 경로와 체크포인트를 확인할 수 있습니다. 실행기는 학습 중 1K-A 평가를 끄며, 최종 체크포인트는 평가 배치 4로 평가합니다. [학습 재개와 평가 명령](RESUME_TRAINING.md)

### 공개 파일 범위

코드, 기존 split·annotation, 실행 설정, 전체 step CSV, GPU 측정 CSV, 로그, 요약 JSON, 초기 6시간 VRAM 그래프를 포함합니다. 영상, 가상환경, 다운로드한 CLIP 가중치와 학습 체크포인트는 포함하지 않습니다. 최종 체크포인트의 해시는 검증 기록에 남아 있으며, 가중치 파일은 원래 실험 PC에 보관되어 있습니다.

`results/`는 과거 실행 기록의 공개 사본입니다. JSON 내부의 `outputs/...`는 당시 실행 경로를 뜻하며 공개 사본은 `results/...`에 있습니다. 개인 PC의 절대 경로는 `<repo>` 또는 `<user-home>`으로 치환했고, 수치와 CSV는 유지했습니다. 원본·공개 사본의 해시는 artifact manifest에서 확인할 수 있습니다.

### 재개 코드 테스트

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

기존 실제 GPU 재개 비교 결과는 [resume_gpu_verification.json](results/resume_gpu_verification.json)에 있습니다. 공개용 복사본에서 다시 실행한 CPU 회귀 테스트 기록은 `results/validation/`에 보관합니다.
