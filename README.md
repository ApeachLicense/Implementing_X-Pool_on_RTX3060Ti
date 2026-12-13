# X-Pool Experiment on RTX 3060 Ti

RTX 3060 Ti 8GiB에서 X-Pool의 공식 평가 재현, 시간 제한 학습과 재개, GradCache 배치 32 학습을 검증한 실험 저장소입니다.


## Twelve B · 24프레임을 12장씩 나눠 검색 점수 평균

내부 1K에서 `fifth_clip_s24`의 1,000-update 체크포인트를 고정하고 τ=1, 평가 배치 4로 실행한다. 영상별 균등 24프레임의 특징을 한 번만 계산한다. 24장 전체로 pooling한 결과가 Seventh의 저장된 점수와 순위에 일치하는지 먼저 확인한다. 같은 특징에서 홀수 위치 12장과 짝수 위치 12장을 나눠 X-Pool을 각각 적용한다. 두 cosine 점수 행렬을 1:1로 평균하고, 평균한 점수로 순위를 새로 계산한다. [실험 규칙](results/twelve/protocol.json) · [구현](run_twelve.py)

주 비교는 동일 24장을 한 번에 처리한 조건 대비 R@1 차이다. 기존 균등 12장과의 비교는 프레임 수도 달라지는 보조 분석이다. 두 비교 모두 쌍을 이룬 1,000개 질의에서 적중 변화, bootstrap 95% 구간 및 exact McNemar 검정을 기록한다. 내부 검증셋을 반복 사용한 탐색 결과로 해석한다.

저장소 루트에서 `& '..\xpool\.venv\Scripts\python.exe' -B -u run_twelve.py`를 실행한다. [기존 24장 비교](results/frame_teacher_20261210/internal_frame_comparison.json)의 로컬 평가 파일과 Eleven의 12장 대조군, 원본 영상과 CLIP이 필요하다. 상태는 `outputs/twelve/status.json`, 원본 행렬은 `outputs/twelve/<실행 시각>/`, 결과는 `results/twelve/<실행 시각>.json`에 저장한다. CPU 회귀 검사 `python -B -m unittest discover -s tests -v`는 CUDA를 숨긴 상태에서 75개 통과, 종료 코드 0이었다.

12월 13일 내부 평가에서 B의 R@1/5/10은 44.6/70.2/79.9%였다. 24장 전체를 한 번에 처리한 대조군은 44.9/70.5/79.9%로 기존 점수와 최대 절대 오차가 0이었다. B에서 1위 후보가 바뀐 질의는 12개였다. 새로 맞힌 1개와 놓친 4개를 합쳐 R@1 차이는 −0.3%p였다. 쌍별 bootstrap 95% 구간은 [−0.8, +0.1]%p, exact McNemar p=0.375였다. 기본 12장 대비 +0.9%p에는 프레임 수 변화가 포함된다. 이번 내부 평가로 분할 평균의 추가 이득은 확인하지 못했다. 전체 실행은 281초로 종료 코드 0이었고 저장한 점수를 다시 평균해 1/5/10위 이내 적중 수 446/702/799개를 확인했다. [실측 결과](results/twelve/20261213_120535_653168.json)

커밋 대상 파일만 별도 폴더에 복사해 동일한 회귀 검사를 다시 실행했다. 이 구성에서는 로컬에 남긴 Ten 테스트 7개가 제외돼 총 68개가 통과했다.

## Eleven A · 질의별 Attention 온도

내부 1K의 저장된 τ=1 점수로 질의별 상위 영상 5개를 찾고, 해당 프레임 엔트로피의 평균을 계산했다. 질의 500개씩 두 묶음으로 나누고 반대 묶음에서 167번째로 작은 평균을 기준으로 삼았다. 기준 이하인 329개 질의에는 τ=0.5, 나머지 671개에는 τ=2를 적용했다. 한 질의의 모든 후보가 같은 온도를 쓴다. 분기 함수에는 정답 ID와 순위를 전달하지 않는다. [사전 규칙](results/eleven/query_protocol.json) · [실행 코드](run_eleven_query.py)

R@1/5/10은 42.8/68.2/77.9%였다. 기존 12장 τ=1보다 1위 적중이 15개 늘고 24개 줄었다. 차이는 −0.9%p, paired bootstrap 95% 구간은 [−2.1, +0.3]%p, exact McNemar p=0.200이었다. 두 묶음에서 순증은 −4, −5개다. 구간은 기준값을 고정한 질의 간 변동을 나타낸다. [실측 결과](results/eleven/query_20261213_120332_951269.json)

저장소 루트에서 CUDA를 숨기고 `python -B -m unittest tests.test_eleven_query -v`와 `python -B -u run_eleven_query.py`를 실행했다. 전용 검사 3개가 통과했고 두 명령 모두 종료 코드 0이었다. 원본 행렬은 `outputs/eleven/query_20261213_120332_951269/scores.npz`에 있다.

## Eleven · 후보별 적응형 Attention 온도

고정 온도 실험의 후속 탐색이다. 질의마다 영상 후보 1,000개를 한꺼번에 비교한다. 기본 온도에서 각 영상의 프레임 가중치 `p`에 대해 `H = −Σ p log(p) / log(12)`를 계산한다. 334번째로 낮은 값 이하인 모든 후보에 τ=0.5, 나머지에 τ=2를 적용한다. 경계의 동점은 같은 온도로 처리한다. 후보 집합이 달라지면 임계값이 바뀔 수 있다. [규칙](results/eleven/adaptive_protocol.json) · [구현](modules/adaptive_attention.py)

평가 명령은 저장소 루트에서 `& '..\xpool\.venv\Scripts\python.exe' -B -u run_eleven_adaptive.py`이다. 기존 내부 `fifth_clip_s24` 체크포인트와 `outputs/eleven/20261213_013419_393517/`의 고정 온도 점수 3개가 필요하다. 체크포인트와 점수 파일 해시를 확인한다. GPU로 영상과 텍스트를 한 번 인코딩하고, 기존 평가와 동일하게 CPU로 전체 후보를 pooling한다. τ=1의 순위와 점수가 재현되면 같은 특징에 적응형 규칙을 적용한다. 100만 쌍 각각의 점수를 해당 고정 온도 파일의 값과 대조한다. 점수의 허용 절대 오차는 1e-5다. 원본 점수·마스크는 `outputs/eleven/adaptive/<실행 시각>/` 아래에 저장한다.

이전의 45.5%는 정답 영상의 엔트로피를 이용해 **질의 전체**의 온도를 사후 선택한 계산이다. 이번 방식은 정답 ID 없이 **후보마다** 온도를 정하므로 두 수치는 직접 대응하지 않는다. 같은 내부 분할을 반복 사용했으며, 엔트로피 3분위 집계와 정답 ID는 사후 분석 및 채점용이다.

### 적응형 평가 결과 (12월 13일)

| 내부 1K · seed 24 | R@1 | R@5 | R@10 |
| --- | ---: | ---: | ---: |
| 고정 τ=1 | 43.7% | 69.0% | 79.5% |
| 후보별 τ=0.5 또는 2 | 42.3% | 68.1% | 78.3% |
| 차이 | −1.4%p | −0.9%p | −1.2%p |

1위에서 19개를 새로 맞히고 33개를 놓쳤다. R@1 차이의 paired bootstrap 95% 구간은 [−2.8, 0.0]%p이고 exact McNemar p=0.0704였다. 추정치는 낮아졌으며 유의수준 5%에서 차이가 확정되지는 않았다. 기존 τ=1을 유지한다. [실측 결과](results/eleven/adaptive_20261213_092542_554181.json)

**사후 분석.** 전체 100만 쌍 중 334,002쌍이 τ=0.5를 적용받았다. 이 후보들이 1위를 차지한 질의는 기본 점수에서 649개, 적응형 점수에서 729개였다. 기본 정답 엔트로피 상위 333개 질의 중 정답에 τ=2를 쓴 312개를 따로 대조했다. 전 후보에 τ=2를 쓴 경우와 정답 점수가 모두 동일했지만 적중은 117개에서 98개로 줄었다. 잃은 19건 모두 τ=0.5가 적용된 다른 영상이 1위였다. 후보별로 온도를 바꿀 때 경쟁 영상의 점수 변화를 함께 고려해야 한다.

검증은 CUDA를 숨긴 `python -B -m unittest discover -s tests -v` 69개 통과, `python -B -u run_eleven_adaptive.py` 155.4초 완료로 두 명령의 종료 코드는 모두 0이었다. 기본 점수 재현 및 적응형 점수 100만 개 대조에서 최대 절대 오차는 모두 0이었다. 추가 학습은 0회였다.

## Eleven · 프레임 Attention 온도와 내부 검색 성능

고정된 `fifth_clip_s24`의 1,000-update 체크포인트를 사용한다. 동일한 내부 1K 질의, 균등 12프레임, 배치 4에서 평가 모드의 프레임 축에만 `softmax((KQ / sqrt(d_head)) / τ)`를 적용한다. CLIP 검색 점수의 logit scale과 학습 동작은 유지한다. [사전 프로토콜](results/eleven/protocol.json) · [실행기](run_eleven.py)

저장소 루트에서 `& '..\xpool\.venv\Scripts\python.exe' -B -u run_eleven.py`로 실행한다. 실행 중복은 잠금으로 차단한다. τ=1에서 기존 질의 순서, 정답 순위, 1위 ID 및 cosine 점수(허용 오차 1e-5)를 확인한 뒤 τ=0.5와 2를 평가한다. 각 조건의 R@1/5/10, 1위 변화, paired bootstrap 구간과 McNemar 검정 결과를 기록한다. 정답 영상에 대한 정규화 엔트로피의 3분위는 τ=1에서 고정하며 사후 진단에만 사용한다. 동일한 내부 표본에서 두 조건을 비교하는 탐색 실험이다.

실행 상태는 `outputs/eleven/status.json`, 원본 순위는 `outputs/eleven/<실행 시각>/`, 단계별 요약은 `results/eleven/<실행 시각>.json`에 남긴다. 세 평가가 끝나면 종료한다. 학습과 공식 1K-A 평가는 실행하지 않는다.

## Ten · Teacher와 Student의 후보 일치

**연구 질문**은 캡션 teacher가 선택한 다른 영상 중 현재 X-Pool도 가장 혼동한 후보만 약화할 때 내부 text-to-video R@1이 개선되는가이다. 사람이 직접 매긴 라벨, AI 예비 판정, FIRE 라벨은 이번 선택·학습·진입 판정에 쓰지 않는다. 학습에는 기존 MSR-VTT 캡션을, 평가는 기존의 단일 정답 ID를 쓴다. 이 설계로 확인할 수 있는 것은 검색 성능과 학습 신호다. 실제로 관련된 영상의 비율은 추정하지 않는다.

각 텍스트 행에서 동일 video ID를 모두 가린다. Eight의 frozen CLIP teacher가 고른 최고 캡션 유사도 후보가 원래 짝의 leave-one-out 유사도 이상이고, 현재 학생의 전체 32열 중 다른 ID 최고 cosine 열과 일치할 때만 선택한다. 동점은 첫 열로 결정한다. 선택 연산은 역전파에서 제외한다. 선택된 셀은 양방향 CLIP 분모에서 0.75배, 나머지는 1배다. One-hot target, 12프레임, 학습률, GradCache 32/4, 추론 점수는 유지한다. [손실 함수](modules/loss.py) · [사전 규칙](results/ten/protocol.json)

1. CPU 회귀 검사와 학습 split·노출·순서·캡션 은행 해시를 확인하고 GPU 10회 smoke의 재계산, 유한한 loss, 선택 쌍 gradient와 체크포인트를 검증한다. Ninth의 기존 학습 capture는 독립 진단으로만 사용한다.
2. 내부 8K 학습과 1K 검증에서 seed 24로 새로 1,000회 업데이트한다. 대조군은 `fifth_clip_s24`, Teacher 단독 비교군은 `eight_negative_s24`다. 각 군의 순열과 매 step 학습률을 대조한다. R@1/5/10, 새 적중과 이탈, paired bootstrap 95% 구간 및 McNemar p를 기록한다.
3. CLIP보다 적중이 순증 10건 이상이고 R@1 차이의 paired 95% 하한이 0보다 크면 선별 기준을 충족한다. Eight와의 차이는 보조 분석이다. 신뢰구간은 고정된 체크포인트 사이의 질의 변동을 나타낸다.
4. **선별 기준 충족 여부와 관계없이 파일럿 결과 저장 후 종료한다.** 12월 12일 실행 범위를 내부 검증까지로 변경했다. `pilot.json`의 `advance`는 사전 기준 충족 여부만 표시한다. 두 seed 9K 본 학습과 공식 1K-A 평가는 보류한다.

실행과 재개 명령은 [재개 문서](RESUME_TRAINING.md)에 있다. `outputs/ten_run/status.json`에 현재 단계, `results/ten/`에 사전 검증과 파일럿 결과를 기록한다.

### Ten 검증 기록

12월 12일 Windows, Python 3.9.18, PyTorch 1.8.1+cu111에서 실행했다. 아래 검사는 모두 종료 코드 0이었다. [입력 해시와 실측 결과](results/ten/preflight.json) · [실험 계획](results/ten/protocol.json)

| 검사 | 명령 | 결과 |
| --- | --- | --- |
| CPU 회귀 | `python -B -u -m unittest discover -s tests -v` | CUDA 비활성, 61개 통과 |
| 노출 및 순서 | `python -B -u ten_pilot.py audit` | 32,000개 학습 쌍과 순서 해시 일치 |
| 실제 GPU | `python -B -u ten_pilot.py smoke --arm agreement` | 10 updates, 11/320쌍 약화, feature replay 통과, 장치 최대 7,002 MiB |
| 재개 검사 | `python -B -m unittest tests.test_ten -v` | 전용 7개 통과. 별도 임시 폴더에서 저장된 신뢰구간을 재비교하고 내용이 다른 결과를 거부하는 동작 확인 |

GPU smoke는 파일럿과 별도 디렉터리에서 실행했다. 자동 실행기는 완료된 smoke를 검증하고 파일럿을 새로 초기화했다. 첫 10회 loss가 모두 일치했다. 학습 실행 후 재시작에서 JSON 배열과 Python 튜플을 같은 값으로 비교하도록 실행기를 보완했다. 최초 실행 파일의 해시는 사전 검증 기록에, 사본은 로컬 `outputs/ten_run/launch_runner.py`에 보존했다.

### Ten 내부 파일럿 결과 (12월 13일)

Seed 24로 1,000회 업데이트한 뒤 내부 1K 질의를 평가했다. 두 대조군 모두 학습 순서, 처리한 32,000쌍과 1,000단계의 학습률이 일치했다. [파일럿 결과와 체크포인트 해시](results/ten/pilot.json)

| 조건 | R@1 (%) | R@5 (%) | R@10 (%) |
| --- | ---: | ---: | ---: |
| CLIP 기준 | 43.7 | 69.0 | 79.5 |
| Eight · Teacher 단독 | 43.4 | 69.1 | 79.5 |
| Ten · Teacher와 Student 일치 | 43.4 | 69.1 | 79.5 |

CLIP 대비 1위 적중 1건을 얻고 4건을 잃었다. R@1 차이는 −0.3%p로 paired bootstrap 95% 구간은 [−0.8, +0.1]%p였다. Eight 대비 1건을 얻고 1건을 잃어 순증은 0건이었다. 사전 기준을 충족하지 못해 파일럿에서 종료했다. 9K 본 학습과 공식 1K-A 평가는 수행하지 않았다.

실행 시점의 [사전 검증 기록](results/ten/preflight.json)과 현재 소스의 해시가 다른 파일은 `run_ten.py`, `run_training_session.py`, `tests/test_ten.py`다. 최초 실행기 사본, 파일럿 체크포인트와 점수 파일의 해시를 각 기록과 대조했다. 저장된 순위에서 1/5/10위 이내 적중 434/691/795건을 재확인했다.

## Ninth · Gradient-level Diagnosis

`eight`에서 Inverted Softmax는 −2.3%p, negative weighting(0.75)은 −0.3%p였다. 후자는 R@1 적중 여부가 7/1,000개만 달라졌다. 이번 브랜치는 **teacher가 고른 negative가 기존 체크포인트의 logit gradient에서 얼마나 큰 비중을 차지하는지** 확인한다. [고정 프로토콜](results/ninth_diagnosis/protocol.json) · [Eight 비교](results/eight_20261211/negative_weighting_comparison.json)

- 기존 `fifth_clip_s24/checkpoint-last.pth` (seed 24, 1,000 updates)와 sixth 캡션 은행의 SHA-256을 검증한다. 내부 학습 8K의 기존 1,000배치에서 seed 24로 32개 배치를 비복원 추출한다(1,024쌍). 데이터 노출/순서 해시를 검증한다. 검증 1K 및 공식 1K-A는 사용하지 않는다.
- 기존 batch 32, chunk 4, 12프레임, 모델 구조와 증강을 유지하고 train mode의 dropout을 고정 seed로 실행한다. CPU는 FP32로 forward하고, CUDA 선택 시 TF32를 활성화한다. 전체 배치의 pooling과 cosine 행렬을 계산한 후 logit gradient를 NumPy float64로 구한다. 기존 최종 가중치를 사용하며 optimizer 업데이트는 0회다.
- 양방향 CLIP의 scaled-logit gradient는 `G=(softmax_row(Z)+softmax_col(Z)-2I)/(2B)`다. Eight의 cross-video 선택 규칙을 그대로 검증하고 선택 pair의 off-diagonal gradient mass 비율(행/열/대칭), 동일 ID 질량, student 최고 cross-video negative와의 중첩을 기록한다.
- 같은 logits와 같은 mask로 weight 1/0.75/0.5/0.25/0.1/0(완전 제외)를 계산한다. 선택 pair gradient 감소, 나머지 negative 및 positive gradient 변화, 상대 L2 및 cosine을 기록한다. 0은 가설 진단이며 실제 학습 후보가 아니다.
- Teacher 선택과 student-hard 미선택 후보를 각각 최대 40개씩 중복 제거 후 고정 추출한다. 질의·후보 영상 ID만 표시하는 블라인드 CSV를 만들고 모델 점수와 그룹은 별도 key에 저장한다. 사람이 원본 영상(가능하면 오디오 포함)을 확인한다. 판정 이후 두 그룹의 관련률 및 부분 oracle 제거의 gradient 변화를 계산한다. **선택 overlap은 오류 상관관계가 아니며** 사람 판정 전에는 teacher의 정확도를 결론내리지 않는다.

### 실행 순서 (Windows / PowerShell, 저장소 루트)

기존 데이터/가중치와 출력은 로컬에 유지한다. 기존 `outputs/fifth_clip_s24/checkpoint-last.pth`, `outputs/sixth_caption_bank/fourth-random_clip-vit-base-patch32.pt`가 필요하다. 별도 worktree라면 원본을 복사하거나 로컬 전용 경로 연결을 설정한다. 기존 결과를 덮어쓰지 않는다.

~~~powershell
$py = '..\xpool\.venv\Scripts\python.exe'
$out = 'outputs/ninth_diagnosis_cpu'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& $py -m unittest discover -s tests -p test_ninth_diagnosis.py -v
if ($LASTEXITCODE -ne 0) { throw 'Ninth tests failed' }
& $py -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw 'Regression tests failed' }
& $py ninth_diagnosis.py capture --device cpu --out $out
if ($LASTEXITCODE -ne 0) { throw 'Capture failed' }
& $py ninth_diagnosis.py analyze --out $out
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed' }
& $py ninth_diagnosis.py prepare-review --out $out
~~~

`capture_manifest.json`은 입력 해시, 실행 장치, precision, 배치 인덱스, 소요 시간과 optimizer 업데이트 수를 기록한다. `gradient_summary.json`에서 전체 수치와 배치별 분포를 확인한다. 같은 PowerShell 세션에서 CUDA를 사용하려면 기존 `CUDA_VISIBLE_DEVICES` 값으로 복원한다.

선택적 dropout 비활성 비교는 별도 디렉터리에 실행한다.

~~~powershell
& $py ninth_diagnosis.py capture --device cpu --mode eval --out outputs/ninth_eval_cpu
& $py ninth_diagnosis.py analyze --out outputs/ninth_eval_cpu
~~~

`$out/blind_review.csv`의 item_id/query/candidate_video_id를 유지하고 judgement에 relevant / irrelevant / uncertain을 기록한다. 후보 ID로 `data/MSRVTT/vids/<id>.mp4` 또는 기존 sibling xpool 영상 경로의 원본을 재생한다. 판정 완료 전에는 `review_key.json` 및 capture/gradient 결과를 판정자에게 보여주지 않는다.

~~~powershell
& $py ninth_diagnosis.py score-review --out $out
~~~

`review_summary.json`은 판정 가능한 표본의 그룹별 관련률과 불확실 수, 확인된 관련 쌍만 제외했을 때의 logit-gradient 변화량을 낸다. 이 부분 oracle은 해당 표본의 개입 효과를 기술할 뿐 전체 False Negative precision이나 실제 retrieval 개선을 입증하지 않는다.

### 판단 및 중단

선택 gradient mass가 작으면 대상 선정과 보정 강도의 효과를 함께 검토한다. 사람 판정으로 teacher 후보의 관련성을 확인한다. 수치 해석의 범위는 고정 체크포인트와 표본 학습 배치다.

### CPU FP32 진단 결과 (12/12)

32개 학습 배치(1,024쌍)를 17분 12초에 처리했다. 다섯 개 진단 테스트와 54개 전체 회귀 테스트가 통과했다. 체크포인트, 캡션 은행, 데이터 노출 및 순서 해시가 사전 기록과 일치했다. [실측 요약](results/ninth_diagnosis/cpu_fp32_summary.json)

Teacher는 다른 영상의 negative 31,742쌍 중 260쌍(0.82%)을 골랐다. 선택된 쌍은 전체 off-diagonal logit gradient 질량의 12.67%를 차지했다. 방향별 비중은 text-to-video 14.22%, video-to-text 11.11%였고 배치별 대칭 비중은 0.27~30.80%였다. Teacher가 고른 쌍 중 62개(23.85%)가 student의 해당 행 최대 cross-video negative와 겹쳤다.

| 분모 가중치 | 선택 쌍 gradient 질량 감소 | 전체 gradient 평균 상대 L2 변화 | 전체 gradient 평균 cosine |
| --- | ---: | ---: | ---: |
| 1.00 | 0.00% | 0.00% | 1.00000 |
| 0.75 | 11.74% | 2.89% | 0.99956 |
| 0.50 | 26.68% | 6.67% | 0.99755 |
| 0.25 | 48.02% | 12.27% | 0.99120 |
| 0.10 | 68.76% | 17.99% | 0.97988 |
| 0.00 | 100.00% | 27.61% | 0.94641 |

가중치 0.75에서 선택 쌍의 gradient 질량은 11.74% 줄었고, 미선택 negative 질량은 0.69% 늘었다. 정답 gradient의 절댓값 합은 0.88% 줄었다. 이 수치는 표본 학습 배치에서 최종 체크포인트에 가중치만 바꿔 적용한 민감도다. 후보의 관련성은 teacher 선택과 student-hard 미선택에서 각각 40건을 뽑아 판정했다.

### 블라인드 AI 예비 판정 (12/12)

단일 AI가 질의와 원본 영상의 프레임 8장을 보고 판정했다. 짧은 동작이 중요한 일부 항목은 추가 프레임을 확인했다. 판정 확정 후 그룹을 공개했다. 판정 가능 항목은 두 그룹 모두 34/40건(85%)이었다. [판정 규칙과 집계](results/ninth_diagnosis/ai_blind_review_summary.json)

| 그룹 | 관련 | 비관련 | 판정 불가 | 판정 가능 표본의 관련률 |
| --- | ---: | ---: | ---: | ---: |
| Teacher 선택 | 9 | 25 | 6 | 26.5% |
| Student-hard 미선택 | 8 | 26 | 6 | 23.5% |

판정 가능 표본의 관련률 차이는 +2.9%p(1건)였다. 판정 불가 12건의 가능한 배정을 모두 고려하면 40건씩의 관련률 차이는 −12.5~+17.5%p 범위다. 이 표본에서는 teacher가 관련 영상을 더 잘 골랐다는 근거가 약했다. 전체 판정은 영상 프레임을 근거로 했으므로 음성에 의존하는 질의에는 한계가 있다.

관련으로 판정된 17쌍을 제외하는 부분 oracle에서는 그 쌍이 기준 negative logit gradient 질량의 1.13%를 차지했고 배치별 평균 상대 L2 변화는 3.56%였다. Teacher 선택 9쌍만 제외했을 때는 2.18%, student-hard 미선택 8쌍만 제외했을 때는 1.50%였다. 이 변화량은 32개 표본 배치와 기존 체크포인트에서 계산했다.

### 독립 사람 블라인드 판정

사용자가 제출한 CSV의 80건을 원래 표본의 질의·후보 영상과 대조하고 같은 CPU capture로 채점했다. 사람 판정은 79/80건에서 관련 여부를 확정했다. 관련으로 분류한 건수는 사람 32건, AI 예비 판정 17건이었다. 두 판정자가 모두 확정한 67건 가운데 55건(82.1%)에서 관련 여부가 일치했다. [사람 판정 집계](results/ninth_diagnosis/human_blind_review_summary.json)

| 그룹 | 관련 | 비관련 | 판정 불가 | 판정 가능 표본의 관련률 |
| --- | ---: | ---: | ---: | ---: |
| Teacher 선택 | 17 | 23 | 0 | 42.5% |
| Student-hard 미선택 | 15 | 24 | 1 | 38.5% |

관련률 차이는 +4.0%p다. 판정 불가 1건을 관련 또는 비관련으로 배정하면 전체 표본의 차이는 +2.5~+5.0%p다. Teacher가 놓친 student-hard 표본에서도 15건이 관련으로 판정됐다. 이 단일 판정 표본에서 현재 teacher의 후보 선택 우위를 뒷받침하는 차이는 작았다.

사람이 관련으로 판정한 32쌍은 기준 negative logit gradient 질량의 1.82%를 차지했다. 이 쌍을 제외했을 때 전체 gradient의 배치별 평균 상대 L2 변화는 4.81%였다. Teacher 선택군의 관련 쌍만 제외하면 2.45%, student-hard 미선택군의 관련 쌍만 제외하면 3.06%였다. 실측 범위는 고정 체크포인트와 32개 학습 배치다.

## Eight 파일럿 · Hubness 보정과 negative weighting

두 검증은 `fifth_clip_s24`의 내부 1K 점수(R@1 43.7%)를 기준으로 비교한다. Inverted softmax는 내부 질의를 500개씩 나눠 반대쪽 폴드로 영상별 보정량을 계산했다. 고정 β=20에서 R@1은 41.4%(−2.3%p, paired 95% CI [−4.4, −0.2]%p)였고 두 폴드 모두 하락했다. 보정 기준 계산에 같은 내부 분할의 질의를 썼으므로 이 수치는 탐색 결과다. 독립 학습 캡션으로 확인하는 조건을 충족하지 못했다. [원 논문 §2.4](https://openreview.net/pdf?id=r1Aab85gg#page=4) · [결과](results/eight_20261211/hubness_probe.json)

Negative weighting은 frozen CLIP 캡션 teacher가 짝지어진 영상만큼 적합하다고 점수 매긴 다른 영상 중 행마다 최대 한 개의 분모 가중치를 0.75로 줄인다. 양방향 분모에 같은 가중치를 쓰고 one-hot target을 유지한다. 내부 seed 24의 32,000쌍, batch 32, GradCache chunk 4, 12프레임, FP32 및 TF32 설정을 대조군과 맞춘다. 전용 CPU gradient 동등성 검사, 전체 CPU 테스트 49개, GPU 10-update smoke를 통과했다. [사전 규칙](results/eight_20261211/protocol.json) · [사전 검증](results/eight_20261211/negative_weighting_preflight.json)

```powershell
$py = '..\xpool\.venv\Scripts\python.exe'
& $py eight_hubness.py
& $py eight_pilot.py audit
& $py eight_pilot.py smoke --arm negative
& $py eight_pilot.py train --arm negative --hours 1.1
& $py export_pilot_scores.py eight_negative_s24 outputs/eight_negative_s24_scores.npz
& $py compare_pilot_scores.py outputs/batch_window_20261203_0100/fifth_clip_s24_scores.npz outputs/eight_negative_s24_scores.npz
```

동일한 `train` 명령으로 그 파일럿의 `checkpoint-last.pth`부터 재개할 수 있다. 기존 frozen caption bank인 `outputs/sixth_caption_bank/fourth-random_clip-vit-base-patch32.pt`를 사용한다.

Seed 24는 1,000 updates를 51분 20초에 완주했다. 장치 최대 VRAM은 6,952 MiB였다. 동일한 1K에서 R@1/5/10은 대조군 43.7/69.0/79.5%, 가중치 적용 43.4/69.1/79.5%였다. R@1 차이의 paired 95% CI는 [−0.8, +0.2]%p였고 후속 seed 진입 기준에 미달했다. [최종 비교](results/eight_20261211/negative_weighting_comparison.json)

## GradCache-64 배치 비교

배치 32·48·64를 내부 검증에서 같은 순서의 32,000쌍으로 비교했다. R@1은 각각 43.7%, 43.9%, 43.5%였다. 배치 64의 32 대비 차이(−0.2%p, paired 95% CI [−1.3, +0.9]%p)는 사전 탈락 기준에 해당하지 않았고, 8GiB에서 완주해 9K 후보로 선택했다. [파일럿과 선택 규칙](TODO.md#2-공식-벤치마크-개선--gradcache--clip-배치-비교)

2026년 12월 7일 배치 64·chunk 4의 9K 학습과 공식 1K-A 평가를 완료했다. 두 배치는 같은 seed에서 각각 5 epoch, 900,000쌍을 학습했고 저장된 epoch별 셔플 순열도 일치했다. 배치 32는 28,125회, 64는 14,065회 업데이트했다. 각 seed의 5번째 epoch 체크포인트로 text-to-video 평가를 실행했다.

| Seed | 배치 32 R@1 / R@5 / R@10 | 배치 64 R@1 / R@5 / R@10 | 64−32 (%p) | 배치 64 학습 시간 / 최대 장치 VRAM |
| --- | --- | --- | --- | --- |
| 24 | 45.4 / 72.5 / 81.6 | 45.2 / 72.4 / 82.1 | −0.2 / −0.1 / +0.5 | 22시간 37분 27초 / 7,459 MiB |
| 25 | 46.1 / 72.9 / 82.0 | 46.1 / 72.4 / 82.5 | 0.0 / −0.5 / +0.5 | 22시간 12분 49초 / 7,413 MiB |

배치 64는 OOM 없이 완료했고 평균 R@1/R@5/R@10 차이는 **−0.10/−0.30/+0.50%p**였다. 두 seed의 학습 시간 합계는 배치 64에서 **44시간 50분**, 배치 32에서 **43시간 16분**이었다. 이 비교에서 배치 64는 업데이트 한 번에 더 많은 후보를 대조하고 같은 데이터 노출량에서 업데이트를 더 적게 수행했다. 주 지표 R@1을 기준으로 GradCache-32 + CLIP을 유지한다. 배치 64의 최고 R@1은 46.1%였고, 공식 체크포인트의 46.9%는 별도 선택 절차로 얻은 참고값이다. [선택 절차와 참고표](TODO.md#0-공식-469의-평가-조건) · [실행 요약과 로그](results/gradcache64_20261207) · [학습·재개 명령](RESUME_TRAINING.md#gradcache-64-학습)

## Sixth pilot — 캡션 일치도 soft target

MSR-VTT는 영상마다 캡션이 약 20개다. 무작위 배치의 다른 영상이 질의 캡션에 정답 영상만큼 맞을 수 있는데, CLIP loss는 그 영상에 target을 전혀 주지 않는다(one-to-many). 이 파일럿은 **영상을 보지 않고 학습되지도 않는 사전학습 CLIP 텍스트 인코더**를 teacher로 써서, 배치 안 후보 영상의 다른 캡션들과 질의 캡션이 얼마나 일치하는지에 따라 target 일부를 나눠 준다. [실험 계획](TODO.md#3-캡션-일치도-soft-target-파일럿--sixth) · [사전 프로토콜](results/sixth_soft_target_20261208/protocol.json)

```text
rel(i, j) = mean cos(f(caption i), f(c)),  c ∈ captions(video j), c ≠ caption i
T_t2v[i, :] = (1 − α)·onehot(i) + α·softmax_j(rel(i, j) / τ)
T_v2t[:, j] = (1 − α)·onehot(j) + α·softmax_i(rel(i, j) / τ)
L = ½ [ CE(T_t2v, softmax_row(s·cos)) + CE(T_v2t, softmax_col(s·cos)) ]
```

- `α = 0.4`, `τ = 0.01`(사전학습 CLIP logit scale 100의 역수)을 학습 전에 고정했다. 대각선 target은 항상 0.6 이상이다. `α = 0`이면 기존 CLIP 구현을 그대로 호출한다.
- 자기 캡션은 자기 영상의 평균에서 뺀다(leave-one-out). 배치 안에 같은 영상이 겹치면 대각선과 같은 teacher 점수를 받는다.
- 캡션 은행은 내부 학습 영상 8,000개의 캡션만 담는다. 학습 분할과 영상 목록·캡션 목록이 다르면 로딩 단계에서 거부한다. 검증 캡션은 target에 들어가지 않는다.
- teacher 특징은 미리 계산한 값이라 gradient 경로와 GPU 메모리를 늘리지 않는다. GradCache는 전체 배치 32의 target으로 loss를 한 번 계산한다. 검색 점수와 평가는 바뀌지 않는다.
- Soft target은 학습 loss 전용이다. 학습 중 평가(`evals_per_epoch>0`)의 검증 loss 계산은 지원하지 않으며, 기존 실행기는 학습 중 평가를 끈다. 학습 데이터 작업자마다 캡션 은행(약 165 MiB)을 복사하므로 RAM 사용량이 늘어난다.
- 대조군은 기존 `fifth_clip_s24`다. CPU audit에서 두 군의 32,000쌍 노출·1,000배치 순서 해시가 일치함을 확인했다.

**파일럿 결과 (2026-12-08, seed 24).** RTX 3060 Ti 8GiB에서 soft target의 1,000 updates를 48분 25초에 완료했다. 최대 장치 VRAM은 6,945 MiB였고, 대조군의 1,000회 학습률 기록과 일치했다.

| 평가 | CLIP R@1 / R@5 / R@10 | Soft target R@1 / R@5 / R@10 | Soft − CLIP (%p) |
| --- | --- | --- | --- |
| 내부 검증 1,000개 질의 | 43.7 / 69.0 / 79.5 | 42.3 / 68.2 / 79.2 | −1.4 / −0.8 / −0.3 |
| 공식 1K-A 보조 평가 (동일 1,000-update 체크포인트) | 41.3 / 67.5 / 78.6 | 40.4 / 65.8 / 77.2 | −0.9 / −1.7 / −1.4 |

내부 R@1에서 34개 질의를 새로 맞혔고 48개를 놓쳤다. 차이의 paired bootstrap 95% CI는 **[−3.2, +0.4]%p**, exact McNemar는 **p=0.151**이었다. 사전 중단 규칙(Δ ≤ 0)에 따라 P2와 9K 학습을 종료 경로에서 제외했다. 신뢰구간은 두 고정 체크포인트에서의 질의 간 변동을 나타낸다. [실행 요약](results/sixth_soft_target_20261208/run_summary.json) · [질의별 비교](results/sixth_soft_target_20261208/paired_comparison.json)

저장소 루트의 PowerShell에서 순서대로 실행한다. `features`는 CLIP 텍스트 특징을 한 번 계산해 `outputs/sixth_caption_bank/`에 저장한다(약 16만 캡션). `audit`는 GPU 없이 순서를 대조하고, 실제 1,000배치의 teacher 통계와 off-diagonal target 표본 CSV를 지정한 경로에 쓴다. 표본 CSV의 `judgement` 열은 관련성 표본 확인에 사용한다.

```powershell
$py = '..\xpool\.venv\Scripts\python.exe'
& $py -m unittest discover -s tests -v
& $py sixth_pilot.py features
& $py sixth_pilot.py audit --output-dir outputs/sixth_teacher_audit
$tau = (Get-Content outputs/sixth_teacher_audit/summary.json -Raw | ConvertFrom-Json).g0_selected_temperature
& $py sixth_pilot.py smoke --arm soft --temperature $tau
```

Smoke의 종료 코드, 재계산 검사, 유한한 loss, VRAM, 체크포인트를 확인한 뒤 학습·평가한다. `--hours`로 나눠 실행하면 같은 명령으로 재개한다.

```powershell
& $py sixth_pilot.py train --arm soft --temperature $tau
& $py sixth_pilot.py eval --arm soft
& $py export_pilot_scores.py sixth_soft_s24 outputs/scores/sixth_soft_s24.npz
& $py compare_pilot_scores.py outputs/scores/fifth_clip_s24.npz outputs/scores/sixth_soft_s24.npz --output outputs/scores/sixth_paired_comparison.json
```

9K 본 학습용 은행과 명령은 [재개 문서](RESUME_TRAINING.md#soft-target-파일럿과-9k-학습)에 있다. `fifth_clip_s24`의 점수 파일이 없으면 `export_pilot_scores.py fifth_clip_s24 outputs/scores/fifth_clip_s24.npz`로 먼저 만든다. 비교 결과에는 R@1/5/10 차이, R@1 개선·하락 질의 수, 질의 단위 paired bootstrap 95% CI(100,000회, seed 24)와 exact McNemar p가 들어간다. 9K 본 학습 진입 기준은 이전 파일럿과 같은 **R@1 +1.0%p 이상, 8GiB 정상 완주**다. GPU 예산 때문에 파일럿 수, 판정 순서, 9K 시작 마감을 [남은 계획](TODO.md#남은-계획--gpu-예산-기준-1208)에 고정했다.

## Seventh — 다중 정답 평가

`sixth`에서 저장한 내부 평가 1,000개 질의의 top-1과 out-of-fold confidence를 재사용한다. TF-IDF 모호도 기준 3분위를 고정하고, 각 구간에서 두 모델 중 하나라도 공식 정답을 놓친 질의를 seed 24로 최대 30개 추출한다. 같은 질의에 두 모델이 추천한 동일한 후보는 한 번만 판정한다.

**AI 예비 판정 (2026-12-10).** 단일 AI 판정자가 질의 문장과 블라인드 프레임 6장을 보고 112개 후보를 관련 50개, 비관련 31개, 판정 불가 31개로 분류했다. 두 모델을 모두 채점할 수 있는 65/90개 표본 질의에서 다중 정답 Hit@1은 CLIP **67.7%**(44/65), soft target **61.5%**(40/65)였다. 차이는 **−6.2%p**(층화 paired bootstrap 95% CI [−13.8, +1.5]%p)였다. 고모호 구간 24개에서는 두 모델 모두 **75.0%**였다. 판정 불가 항목의 가능한 정답 배정에 따라 전체 추출 표본 90개의 차이는 **−13.3~+4.4%p** 범위다. 이 범위는 신뢰구간과 별개다. 결과는 고정 체크포인트 두 개와 단일 AI 판정에 한정되며 독립 사람 판정이 남아 있다. [예비 채점](results/seventh_one_to_many_20261210/ai_paired_hit_at_1.json) · [판정 절차 및 민감도](results/seventh_one_to_many_20261210/review_manifest.json)

```powershell
$py = '..\xpool\.venv\Scripts\python.exe'
& $py seventh_eval.py prepare
```

`.cache/seventh_one_to_many/index.html`에서 질의와 후보 영상의 균등 샘플 프레임 6장을 본다. 후보 캡션, 모델, 모호도, 모델별 순위는 화면에서 가린다. `labels.csv`의 `judgement` 열에 `relevant`, `irrelevant`, `uncertain` 중 하나를 기록한다. 영상의 주요 내용이 질의와 부합하면 `relevant`로 표시한다. 프레임에서 판별하기 힘든 경우에는 `uncertain`을 사용한다. 파일의 항목 ID는 유지한다.

```powershell
& $py seventh_eval.py score --output .cache/seventh_one_to_many/paired_hit_at_1.json
```

공식 정답은 자동으로 적중 처리하고, 양쪽 top-1이 모두 판정 가능한 표본에서 단일·다중 정답 Hit@1과 차이를 보고한다. 95% 신뢰구간은 모호도 층을 유지하며 같은 질의를 10,000회 쌍으로 재표집한다. 같은 표본에서 `correct − confidence`의 모호도 기울기도 비교한다. 점수의 해석 범위는 판정 가능한 실패 표본이며, 보고서에는 층별 모집단·추출·판정 수를 함께 기록한다. 모델과 영상 ID를 담은 `scoring_key.json`은 채점 시에만 사용한다.

`prepare --help`에서 점수 파일, calibration CSV 디렉터리, 영상 및 생성 경로를 지정할 수 있다. 이 실행은 CPU에서 기존 결과와 로컬 영상 파일을 읽는다. 판정용 프레임은 `.cache/`에 보관한다. [분석 계획](TODO.md#1-기존-체크포인트로-one-to-many-분석)

### 공식 1K-A FIRE 보조 평가

같은 `fifth_clip_s24`와 `sixth_soft_s24`의 1,000-update 체크포인트로 공식 1K-A 순위를 내보내 FIRE의 사람 관련성 라벨과 대조한다. 평가에 쓰는 분할을 `--split 1ka`로 지정한다. `--split internal`이 기본이며 기존 내부 검증 명령과 호환된다.

로컬 1K-A와 FIRE가 사용한 JSFusion 분할의 질의–정답 1,000쌍은 순서까지 일치했다. 두 체크포인트의 공식 R@1/5/10을 재현했다. FIRE 사람 판정으로 공식 오답 가운데 CLIP **211개**, soft target **214개**의 1위 영상이 질의와 관련 있다고 확인했다.

| 평가 범위와 지표 | CLIP | Soft target |
| --- | ---: | ---: |
| 공식 R@1 · 전체 1,000개 | 41.3% | 40.4% |
| 원본 FIRE 이진 판정이 있는 top-1 · 전체 1,000개 | 89.9% | 90.1% |
| 공식 정답과 FIRE를 합쳐 확정 가능한 top-1 · 전체 1,000개 | 91.2% | 91.5% |
| 단일 정답 R@1 · 양쪽 판정 가능 질의 880개 | 46.4% | 45.5% |
| 다중 정답 Correct@1 · 같은 880개 | 69.4% | 68.5% |

공통 880개에서 다중 정답은 두 모델에 각각 **203개**의 적중을 더했다. Correct@1의 soft − CLIP 차이는 **−0.91%p**로 단일 정답 기준과 같았다. 다중 정답 차이의 paired 95% 신뢰구간은 **[−2.61, +0.80]%p**, exact McNemar는 **p=0.358**이었다. 이 비교는 FIRE의 기존 후보 판정과 공식 정답으로 두 모델을 함께 평가할 수 있었던 질의에 한정된다. [집계 결과](results/seventh_fire_1ka_20261210/fire_comparison.json)

`$fire`에 FIRE의 `fire_msrvtt_dataset.json`과 FIRE 다운로드 스크립트가 참조하는 CLIP4Clip 배포 파일의 `MSRVTT_JSFUSION_test.csv`를 둔다. [공개 판정 파일](https://github.com/facebookresearch/mm-retrieval-evaluation/blob/main/data/fire_msrvtt_dataset.json) · [참고 분할 배포 원본](https://github.com/ArrowLuo/CLIP4Clip/releases/download/v0.0/msrvtt_data.zip) · [FIRE 논문](https://aclanthology.org/2023.findings-eacl.3/)

```powershell
$py = '..\xpool\.venv\Scripts\python.exe'
$fire = '.cache/fire_1ka_20261210'
& $py export_pilot_scores.py fifth_clip_s24 "$fire/fifth_clip_s24_1ka.npz" --split 1ka
& $py export_pilot_scores.py sixth_soft_s24 "$fire/sixth_soft_s24_1ka.npz" --split 1ka
& $py evaluate_fire_1ka.py --fire-reference-split "$fire/MSRVTT_JSFUSION_test.csv" `
    --fire-labels "$fire/fire_msrvtt_dataset.json" --clip-scores "$fire/fifth_clip_s24_1ka.npz" `
    --soft-target-scores "$fire/sixth_soft_s24_1ka.npz" --output-dir "$fire/comparison"
```

두 분할과 순위 파일의 질의 문장·정답 영상 ID를 순서까지 검증하고, `(질의 문장, 예측 영상 ID)`로 FIRE를 조회한다. 공식 정답이 1위면 적중으로 처리한다. FIRE 관련, 비관련, 판정 불일치와 미판정을 구분한다. 공식 R@1은 전체 1,000개에서, paired Correct@1은 두 모델 모두 1위 관련성을 확정할 수 있는 공통 질의에서 계산한다. 모델별 FIRE 판정률과 공통 판정률을 함께 보고한다. 이 평가에서 생긴 외부 라벨은 공식 1K-A의 보조 분석에 사용한다.

### 추론 프레임 수와 teacher 후보 점검

같은 `fifth_clip_s24` 체크포인트와 내부 검증 1,000개 질의에서 균등 추론 프레임 수만 바꿨다. 12장 R@1/5/10은 **43.7/69.0/79.5%**, 24장은 **44.9/70.5/79.9%**였다. R@1 차이 **+1.2%p**의 paired 95% CI는 **[−0.1, +2.5]%p**였다. 24장 평가는 배치 4에서 4분 7초, 최대 장치 메모리 2,862 MiB였다. [내부 비교 기록](results/frame_teacher_20261210/internal_frame_comparison.json)

내부 결과를 본 뒤 24장을 고정해, 두 GradCache-32 + CLIP 9K 체크포인트의 5 epoch 결과를 공식 1K-A에서 짝지어 비교했다. Seed 24의 R@1은 **45.4% → 45.8%**, seed 25는 **46.1% → 45.7%**였고 두 seed 평균은 **45.75%**로 같았다. 평균 차이의 질의 단위 paired 95% CI는 **[−1.3, +1.3]%p**였다. FIRE의 공통 판정 표본에서 24−12 Correct@1은 seed 24 **−0.44%p**, seed 25 **0.00%p**였다. [공식 1K-A 비교](results/frame_teacher_20261210/official_frame_comparison.json) · [FIRE 보조 분석](results/frame_teacher_20261210/official_fire_frame_diagnostic.json)

학습 배치의 teacher 가중치 상위 50개와 기존 무작위 후보에서 고정 추출한 50개는 후보 캡션·가중치를 가리고, 질의와 균등 프레임 8장으로 AI가 예비 판정했다. 상위 50개는 관련 26개, 비관련 12개, 판정 불가 12개였다. 무작위 50개는 각각 3개, 45개, 2개였다. 판정 범위는 추출한 학습 표본이며, 사람 판정용 원본은 보존했다. [AI 예비 판정](results/frame_teacher_20261210/teacher_frame_audit.json)

상위군에서 판정 가능한 38개를 비교했을 때, frozen CLIP의 8장 중 최대 영상–질의 cosine AUC는 **0.702**, 기존 캡션 관련도 AUC는 **0.798**이었다. 차이는 **−0.096**(paired 95% CI [−0.330, +0.125])이었다. 이번 학습 표본에서 최대 프레임 점수를 추가 정답 필터로 채택할 근거가 약해 GPU 학습은 기존 판정을 유지했다. [영상 점수 비교](results/frame_teacher_20261210/teacher_video_probe.json)

**`seventh` 결론.** FIRE 사람 판정에서 공식 정답을 놓친 1위 영상 중 실제로 질의와 관련된 경우를 확인했다. 같은 질의를 다중 정답으로 채점해도 soft target의 상대 순위는 달라지지 않았다. 24장 추론은 공식 두 seed 평균 R@5에서 **+0.50%p**, R@10에서 **+0.75%p**였지만, R@1은 같았고 평균 실행 시간은 약 1.6배였다. 주 지표 R@1과 실행 비용을 기준으로 **GradCache-32 + CLIP, 추론 12장**을 유지한다. [FIRE 비교](results/seventh_fire_1ka_20261210/fire_comparison.json) · [프레임 비교](results/frame_teacher_20261210/official_frame_comparison.json)

## Fifth pilot

Chuang et al.의 DCL Fig. 3에서 positive 샘플 하나를 쓰는 식을 X-Pool의 양방향 loss에 적용한다. 배치 크기 `B`에서 한 질의당 `N = B - 1`개 비교 후보의 지수 합을 `U`, 대각선 positive의 지수 항을 `P`, 기존 CLIP의 logit scale을 `s`로 두고 아래 식을 적용한다.

```text
G = max((U - N * tau_plus * P) / (1 - tau_plus), N * exp(-s))
L = log(P + G) - log(P)
```

행과 열의 평균으로 최종 loss를 구한다. 로그잇에 같은 offset을 적용해 지수 연산을 안정화한다. `tau_plus=0`에서는 CLIP 구현을 직접 호출한다. 첫 파일럿에서는 `tau_plus=0.01`에 고정하고 기존 sampler와 검색 점수를 사용한다. [실험 가설 및 판정](TODO.md#02-debiased-contrastive-learning) · [원 논문](https://arxiv.org/pdf/2007.00224)

```powershell
$py = '..\xpool\.venv\Scripts\python.exe'
& $py fifth_pilot.py audit
& $py -m unittest discover -s tests -v
& $py fifth_pilot.py smoke --arm dcl
```

10-step smoke의 종료 코드, 재계산 검사, 유한한 loss, VRAM과 체크포인트를 확인한 뒤 두 군을 순차 실행한다.

```powershell
foreach ($arm in 'clip', 'dcl') {
    & $py fifth_pilot.py train --arm $arm
    if ($LASTEXITCODE -ne 0) { break }
    & $py fifth_pilot.py eval --arm $arm
    if ($LASTEXITCODE -ne 0) { break }
}
```

`train`에 `--hours`를 지정하면 세션 단위로 저장할 수 있고 동일 군의 train 명령으로 이어간다. 결과는 `outputs/fifth_clip_s24/`, `outputs/fifth_dcl_s24/`에 저장한다. 본 학습 진입 판단에는 1,000번째 업데이트의 내부 R@1을 사용한다.

### 결과

2026년 12월 2일 seed 24의 두 군을 각 1,000 updates 학습하고 내부 검증 1,000개 질의로 평가했다. 체크포인트에 저장된 배치 순열과 두 학습률의 전체 기록이 일치했다.

| 조건 | R@1 | R@5 | R@10 | 학습 세션 시간 | 장치 VRAM 최대 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CLIP | 43.7% | 69.0% | 79.5% | 45분 57초 | 6,662 MiB |
| DCL (`tau_plus=0.01`) | 42.8% | 69.1% | 79.3% | 45분 31초 | 6,636 MiB |
| DCL−CLIP | −0.9%p | +0.1%p | −0.2%p | | |

두 군 모두 8GiB에서 정상 종료했다. DCL은 사전 R@1 기준인 +1.0%p에 미달해 이 설정의 9K 본 학습을 보류했다. GradCache-32 + CLIP을 기준으로 유지한다. [실행 요약과 로그](results/dcl_pilot_20261202)

## Fourth pilot

같은 영상의 서로 다른 캡션을 함께 배치하는 후속 파일럿이다. seed 24의 A(무작위 CLIP), B(캡션 쌍 CLIP), C(캡션 쌍 SupCon)를 동일한 내부 검증 질의로 비교한다. 배치 구성과 본 학습 진입 기준은 [TODO](TODO.md)에 기록했다.

저장소 루트의 PowerShell에서 다음 명령으로 배치 통계를 재현한다. `audit`는 영상 디코딩과 모델 로딩 없이 실제 데이터 로더에서 노출·순서 해시 및 중복 횟수를 출력한다. 이 PC에서는 형제 폴더 `xpool`의 가상환경과 로컬 영상·CLIP 가중치를 사용한다.

```powershell
$py = '..\xpool\.venv\Scripts\python.exe'
& $py fourth_pilot.py audit
& $py -m unittest discover -s tests -v
```

GPU 실행 단계에서는 먼저 아래 smoke를 단독 실행한다. 종료 코드 0, 프로필의 10 updates와 유한한 loss, 재계산 검사 통과, VRAM, checkpoint를 확인한다. Smoke는 별도 출력 폴더를 사용한다.

```powershell
& $py fourth_pilot.py smoke --arm C
```

이후 A, B, C 순으로 학습한다. 조건별 1,000 updates가 완료되면 내부 검증 1,000개 질의를 배치 4로 평가한다. 제한된 세션에서는 예를 들어 `train --arm A --hours 0.5`로 시간을 지정한다. 같은 조건의 train 명령을 다시 실행하면 해당 checkpoint에서 재개한다.

```powershell
foreach ($arm in 'A', 'B', 'C') {
    & $py fourth_pilot.py train --arm $arm
    if ($LASTEXITCODE -ne 0) { break }
    & $py fourth_pilot.py eval --arm $arm
    if ($LASTEXITCODE -ne 0) { break }
}
```

출력은 `outputs/fourth_{A,B,C}_s24/`에 조건별로 저장한다. `monitor_report.json`에 장치 VRAM과 시간, `training_steps.csv`와 세션별 CSV에 loss·LR·중복 여부, `internal_eval.log`에 최종 R@1/5/10이 남는다. 완료한 평가 명령을 다시 호출하면 저장한 결과를 표시한다.

2026년 12월 2일 세 조건이 모두 최대 6,667 MiB의 장치 VRAM으로 완주했다. 내부 검증 R@1은 A 43.7%, B 43.9%, C 44.1%였다. C의 A 대비 +0.4%p는 진입 기준인 +1.0%p에 미달해 9K 본 학습을 보류하고 GradCache-32 + CLIP을 기준으로 유지한다. [결과와 판정](TODO.md#파일럿-결과--2026-12-02) · [실행 요약과 질의별 순위](results/fourth_caption_batch_20261202)

## 기존 실험 결과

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

## 코딩 에이전트 작업 지침

자동화된 구현·실험 작업은 AGENTS의 공통 연구 원칙을 따른다. README는 실행 프로토콜, TODO는 실험 상태, RESUME_TRAINING은 학습 재개 절차를 정의한다. `third` 브랜치에서는 SupCon의 두 seed 비교를 완료했다. 후속 논문은 별도 요청 시 진행한다. [공통 연구 지침](AGENTS.md) · [TODO](TODO.md) · [학습 재개 절차](RESUME_TRAINING.md)

## 코드 출처

기반 코드는 [layer6ai-labs/xpool](https://github.com/layer6ai-labs/xpool)의 커밋 [`bc88718199007d395136adc99a3e69adbee874a0`](https://github.com/layer6ai-labs/xpool/tree/bc88718199007d395136adc99a3e69adbee874a0)입니다. 원 논문은 **X-Pool: Cross-Modal Language-Video Attention for Text-Video Retrieval, CVPR 2022**입니다. 저자, 논문 인용 형식과 원본 사용법은 [원본 README](README_UPSTREAM.md)에 보존했습니다. 이 저장소는 해당 구현을 바탕으로 수행한 별도 실험 기록입니다.

추가 코드는 시간 제한, 측정, 부분 epoch 재개, 셔플·난수 상태 저장과 회귀 테스트를 제공합니다. 모델 구조는 유지했고, 별도 entry point에서 margin loss 대조 실험을 수행했습니다. 이 파일럿에서는 R@1 개선을 확인하지 못했습니다.

## 준비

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

## 8GiB에서 GradCache-32 학습

PowerShell에서 새 실험 이름을 지정해 시작합니다.

```powershell
.\.venv\Scripts\python.exe run_training_session.py --hours 7 --exp-name msrvtt9k_gradcache32_s24 --batch-size 32 --grad-cache-chunk-size 4 --seed 24
```

같은 실험 이름과 설정으로 다시 실행하면 `checkpoint-last.pth`에서 이어갑니다. 실행 전에 `--dry-run`으로 데이터 경로와 체크포인트를 확인할 수 있습니다. 실행기는 학습 중 1K-A 평가를 끄며, 최종 체크포인트는 평가 배치 4로 평가합니다. [학습 재개와 평가 명령](RESUME_TRAINING.md)

## Third experiment: SupCon

[Supervised Contrastive Learning (NeurIPS 2020)](https://arxiv.org/abs/2004.11362)의 Eq. (2)를 양방향 text-video contrastive loss로 변형했다. 동일 `video_id`의 모든 교차 모달 조합을 positive로 사용하고, 각 anchor의 positive log-probability를 평균한다. 중복 ID가 없으면 기존 CLIP loss를 그대로 호출한다. 다른 영상 ID의 의미상 일치 여부는 아직 다루지 않는다.

기존 sampler, encoder, pooling, GradCache 및 평가 유사도는 유지한다. 기본 loss는 `clip`으로 남겨 동일 조건 대조 실험을 지원한다. 학습 재개 시 같은 loss 및 실험 이름을 지정한다. 기존 CLIP checkpoint를 SupCon 학습 재개에 사용하지 않는다.

### 1. CPU 회귀 테스트

저장소 루트에서 PowerShell로 실행한다. GPU 학습 전에 아래 테스트가 모두 통과해야 한다.

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_second_experiment.py -v
~~~

검증 항목:

- 모든 video ID가 서로 다르면 기존 CLIP loss 및 gradient와 정확히 일치하는지 확인
- 중복 video ID에 대한 양방향 multi-positive loss 및 gradient가 수식과 일치하는지 확인
- 서로 다른 microbatch에 positive가 있을 때 full-batch와 GradCache의 gradient가 일치하는지 확인
- gradient accumulation 및 학습 실행 명령의 SupCon 옵션 전달 확인

### 2. GPU smoke test (RTX 3060 Ti, 10 updates)

CPU 테스트 통과 후 실제 MSR-VTT 데이터와 CLIP을 사용해 유효 배치 32, microbatch 4로 짧게 실행한다. Smoke test의 출력은 본 학습과 분리한다.

~~~powershell
.\.venv\Scripts\python.exe run_training_session.py --hours 0 --max-steps 10 --exp-name supcon32_smoke_s24 --batch-size 32 --grad-cache-chunk-size 4 --loss supcon --seed 24 --check-recompute
~~~

필요하면 명령 끝에 `--dry-run`을 붙여 데이터 경로와 실행 설정을 먼저 확인한다. `--hours 0`은 시간 제한을 끄고 `--max-steps 10`은 optimizer update를 최대 10회로 제한한다.

통과 기준: 정상 종료, 10 updates 완료, 유한한 loss, GradCache feature 재계산 검사 통과, CUDA OOM 없음, checkpoint 저장 확인. `outputs/supcon32_smoke_s24/`의 training log, monitor report, training profile 및 checkpoint를 확인한다. 무작위 배치에서 중복 ID가 없을 수도 있으므로 실제 다중 positive 처리의 정확성은 CPU 테스트로 별도 검증한다. Smoke test는 성능 평가가 아니며 본 학습에 해당 체크포인트를 사용하지 않는다.

### 3. 본 학습 (Seed 24, 25)

기존 GradCache-32 비교 실험과 동일하게 두 seed에서 각각 5 epochs를 학습한다.

| 항목 | 설정 |
| --- | --- |
| 데이터 | MSR-VTT 9K train / 1K-A 최종 평가 |
| 유효 배치 / microbatch | 32 / 4 |
| Seed | 24, 25 |
| Epochs | 5 |
| Optimizer updates | seed당 28,125 |
| CLIP / pooling learning rate | 1e-6 / 3e-5 |
| Loss | SupCon |
| 초기화 | 기존 사전학습 CLIP 및 새 X-Pool pooling |
| 세션 | 7시간 단위, 동일 설정으로 재개 |

Seed 24:

~~~powershell
.\.venv\Scripts\python.exe run_training_session.py --hours 7 --exp-name supcon32_s24 --batch-size 32 --grad-cache-chunk-size 4 --loss supcon --seed 24
~~~

Seed 25:

~~~powershell
.\.venv\Scripts\python.exe run_training_session.py --hours 7 --exp-name supcon32_s25 --batch-size 32 --grad-cache-chunk-size 4 --loss supcon --seed 25
~~~

8GiB GPU 한 장에서 두 실행을 동시에 시작하지 않는다. 각 seed의 첫 실행은 새 실험 디렉터리에서 시작하고, 시간이 끝나면 같은 명령을 다시 실행해 해당 실험의 `checkpoint-last.pth`에서 5 epochs 완료까지 이어간다. Smoke test나 기존 CLIP loss의 체크포인트로 재개하지 않는다. 완료 여부는 training profile 및 checkpoint의 epoch/update 기록으로 확인한다.

### 4. 비교 및 최종 평가

기존 GradCache-32 CLIP loss의 seed별 결과를 기준으로 비교한다. 같은 seed에서 초기화, 데이터 순서, optimizer, learning rate schedule, epoch 및 update 예산을 맞춘다. 기존 기록의 조건이 일치하지 않거나 가중치가 없다면 별도 baseline 실행을 고려한다. 새 대조군이 필요한 경우 위 명령에서 `--loss clip`으로 바꾸고 각각 `clip32_control_s24`, `clip32_control_s25`처럼 별도 실험 이름을 사용한다.

2026년 12월 1일 두 seed의 5 epochs 및 최종 평가를 완료했다. 학습 중 `evals_per_epoch=0`을 유지했고, 각 seed의 `global_step=28125`, `partial_epoch=false`인 최종 체크포인트를 MSR-VTT 1K-A에서 배치 4로 한 번씩 평가했다. 각 seed의 CLIP 대조군과 **5개 epoch의 셔플 순열, 28,125스텝의 CLIP·pooling 학습률 기록**이 모두 일치했다. [평가 명령](RESUME_TRAINING.md) · [실행·검증 기록](results/supcon_20261201/run_summary.json)

| Seed | CLIP R@1 / R@5 / R@10 | SupCon R@1 / R@5 / R@10 | 차이 (%p) |
| --- | --- | --- | --- |
| 24 | 45.4% / 72.5% / 81.6% | 45.2% / 73.0% / 81.5% | −0.2 / +0.5 / −0.1 |
| 25 | 46.1% / 72.9% / 82.0% | 45.8% / 73.2% / 81.9% | −0.3 / +0.3 / −0.1 |

**R@1은 평균 −0.25%p**, R@5는 +0.40%p, R@10은 −0.10%p였다. 사전에 정한 채택 기준은 두 seed 모두 R@1 개선, 평균 +1.0%p 이상, 8GiB에서 메모리 오류 없이 완주하는 것이었다. SupCon은 VRAM 조건을 충족했고 R@1 기준은 미달했다. 이번 설정의 채택을 보류하고 **GradCache-32 + CLIP을 본 학습 기준으로 유지**한다. [사전 기록한 판정 기준](results/supcon_20261201/protocol.json) · [Seed 24 평가 로그](results/supcon_20261201/seed24_evaluation.txt) · [Seed 25 평가 로그](results/supcon_20261201/seed25_evaluation.txt)

| SupCon seed | 학습 프로세스 시간 합계 | 장치 VRAM 최대 | 중복 video ID 배치 |
| --- | ---: | ---: | ---: |
| 24 | 22시간 23분 37초 | 7,375 MiB | 1,432 / 28,125 (5.09%) |
| 25 | 22시간 23분 31초 | 7,583 MiB | 1,442 / 28,125 (5.13%) |

시간 합계에는 모델 로딩·재개·저장이 포함된다. 장치 VRAM에는 데스크톱 등 다른 프로세스가 포함된다. 추가 positive 적용 범위는 동일 `video_id`가 함께 등장한 약 5.1%의 배치였다. Positive-aware sampler와 하이퍼파라미터 변경은 내부 검증셋의 별도 실험 항목이다. [검수와 후속 과제](TODO.md)

## 공개 파일 범위

코드, 기존 split·annotation, 실행 설정, 전체 step CSV, GPU 측정 CSV, 로그, 요약 JSON, 초기 6시간 VRAM 그래프를 포함합니다. 영상, 가상환경, 다운로드한 CLIP 가중치와 학습 체크포인트는 포함하지 않습니다. 최종 체크포인트의 해시는 검증 기록에 남아 있으며, 가중치 파일은 원래 실험 PC에 보관되어 있습니다.

`results/`는 과거 실행 기록의 공개 사본입니다. JSON 내부의 `outputs/...`는 당시 실행 경로를 뜻하며 공개 사본은 `results/...`에 있습니다. 개인 PC의 절대 경로는 `<repo>` 또는 `<user-home>`으로 치환했고, 수치와 CSV는 유지했습니다. 원본·공개 사본의 해시는 artifact manifest에서 확인할 수 있습니다.

## 재개 코드 테스트

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

기존 실제 GPU 재개 비교 결과는 [resume_gpu_verification.json](results/resume_gpu_verification.json)에 있습니다. 공개용 복사본에서 다시 실행한 CPU 회귀 테스트 기록은 `results/validation/`에 보관합니다.
