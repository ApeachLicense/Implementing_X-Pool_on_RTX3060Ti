# X-Pool 분할 학습과 재개

PowerShell에서 이 파일이 있는 저장소 루트로 이동한 뒤 실행합니다.

## Ten 내부 파일럿 실행과 재개

이 PC의 저장소 루트에서 아래 명령 하나로 실행한다. 실행 중인 작업은 `outputs/ten_run/status.json`과 해당 실험의 `training_steps.csv`에서 확인한다. 두 번째 실행은 잠금으로 차단된다.

```powershell
& '..\xpool\.venv\Scripts\python.exe' -B -u run_ten.py
```

내부 파일럿의 두 대조군과 점수 파일, 학습용 캡션 은행, Ninth의 CPU capture가 필요하다. 기존 테스트나 smoke와 다른 실험 폴더를 쓴다. 내부 평가가 끝나면 종료하며 본 학습으로 이어지지 않는다. PC 종료나 오류로 프로세스가 끝난 경우 원인을 확인하고 같은 명령을 쓴다. 저장된 체크포인트가 없는 불완전한 실행이나 기록이 서로 다른 경우 자동으로 덮어쓰지 않는다.

## GradCache-32 학습

새 실험에는 배치 32, chunk 4, 새 실험 이름을 지정합니다. 같은 명령을 다시 실행하면 해당 실험의 `checkpoint-last.pth`에서 이어갑니다.

```powershell
$py = '.\.venv\Scripts\python.exe'
$run = 'msrvtt9k_gradcache32_s24'
& $py run_training_session.py --hours 7 --exp-name $run --batch-size 32 --grad-cache-chunk-size 4 --seed 24
```

세션별 시간은 `--hours`로 조정합니다. `--hours 0`은 시간 제한을 해제하며, 학습은 총 5 epoch에서 종료합니다. `--dry-run`을 붙이면 사용할 경로와 명령을 확인할 수 있습니다. 데이터와 CLIP이 다른 위치에 있으면 각각 `--videos-dir`과 `--clip-model-path`를 지정합니다.

대조군을 재현할 때는 새 실험 이름을 사용하고 `--grad-cache-chunk-size 4` 대신 `--accumulation-chunk-size 4`를 지정합니다. 재개에는 체크포인트와 같은 배치 크기, chunk 설정, seed 및 loss가 필요합니다. SupCon은 [README의 실행 명령](README.md#third-experiment-supcon)에 따라 `--loss supcon`과 해당 실험 이름을 유지합니다. 기존 CLIP loss 또는 smoke test 체크포인트에서 SupCon 본 학습을 재개하지 않습니다. 공통 실험 지침은 [AGENTS.md](AGENTS.md)를 참고합니다.

최종 체크포인트에서 `global_step=28125`와 `partial_epoch=false`를 확인한 뒤 1K-A를 평가합니다. 아래 경로는 데이터와 CLIP을 저장소 안에 둔 경우의 예입니다.

```powershell
& $py test.py --exp_name $run --videos_dir data/MSRVTT/vids --clip_model_path openai/clip-vit-base-patch32 --huggingface --dataset_name MSRVTT --msrvtt_train_file 9k --load_epoch 5 --batch_size 4 --eval_batch_size 4 --num_workers 2 --no_tensorboard
```

## GradCache-64 학습

배치 비교를 재현할 때는 batch 64, chunk 4, CLIP loss를 지정하고 seed별로 실험 이름을 분리합니다. 같은 실험을 재개할 때는 배치·chunk·seed·실험 이름을 동일하게 유지합니다.

```powershell
$seed = 24
$run = "gradcache64_full_s$seed"
& $py run_training_session.py --hours 7 --exp-name $run --batch-size 64 --grad-cache-chunk-size 4 --loss clip --seed $seed
```

Seed 25에서는 `$seed`를 25로 지정합니다. `global_step=14065`, `partial_epoch=false`를 확인하고 위 배치 4 평가 명령에 해당 `$run`과 `--seed $seed`를 사용합니다. [비교 결과](README.md#gradcache-64-배치-비교)

## Soft target 파일럿과 9K 학습

파일럿은 `sixth_pilot.py train --arm soft --temperature 0.01 --hours 0.5`처럼 audit에서 고정한 온도로 같은 군을 반복 실행하면 `outputs/sixth_soft_s24/checkpoint-last.pth`에서 재개한다. 체크포인트에는 `α`, `τ`, 캡션 은행의 SHA-256이 저장되며, 다른 값이나 다른 은행으로는 재개를 거부한다. [실행 순서](README.md#sixth-pilot--캡션-일치도-soft-target)

진입 기준을 통과해 9K로 학습할 때는 9K 학습 영상 9,000개의 캡션 은행을 따로 만든다. 내부 파일럿 은행(8,000개 영상)은 9K 분할 검사에서 거부된다. 은행은 한 번만 만들고 두 seed가 같은 파일을 쓴다.

```powershell
& $py sixth_pilot.py features --split 9k
$seed = 24
$run = "soft_target32_s$seed"
$tau = (Get-Content outputs/sixth_teacher_audit/summary.json -Raw | ConvertFrom-Json).g0_selected_temperature
& $py run_training_session.py --hours 7 --exp-name $run --batch-size 32 --grad-cache-chunk-size 4 --loss soft_target --soft-target-features outputs/sixth_caption_bank/9k_clip-vit-base-patch32.pt --soft-target-temperature $tau --seed $seed
```

Seed 25에서는 `$seed`를 25로 지정한다. `global_step=28125`, `partial_epoch=false`를 확인한 뒤 위의 배치 4 평가 명령으로 1K-A를 평가한다. 평가는 검색 점수만 쓰므로 `--loss`를 지정하지 않는다.

## DCL 내부 파일럿

시간 제한으로 나눠 실행할 때는 `fifth_pilot.py train --arm clip --hours 0.5` 또는 `fifth_pilot.py train --arm dcl --hours 0.5`를 같은 군에서 반복합니다. 각 군은 해당 출력 폴더의 `checkpoint-last.pth`에서 재개하며, DCL은 `tau_plus=0.01`을 유지합니다. 2026년 12월 2일 파일럿은 두 군 모두 1,000 updates를 완료했고 진입 기준에 따라 9K 본 학습을 보류했습니다. [파일럿 결과](README.md#fifth-pilot)

## 기존 배치 4 실험

2026년 11월 8일에는 최대 7시간 실행합니다.

```powershell
.\.venv\Scripts\python.exe run_training_session.py --hours 7
```

2026년 11월 9일에는 저장된 위치부터 최대 10시간 실행합니다.

```powershell
.\.venv\Scripts\python.exe run_training_session.py --hours 10
```

시간은 각 실행의 학습 시작 시점부터 새로 계산합니다. 총 목표는 기존 실험과 같은 5 epoch입니다. 5 epoch를 마치면 시간 예산이 남아 있어도 종료합니다. 마지막 optimizer 업데이트와 체크포인트 저장 때문에 설정 시간보다 몇 초 더 걸릴 수 있습니다.

기본 설정은 MSR-VTT 9K, 배치 4, FP32, 12프레임, 224×224, 데이터 작업자 2개입니다. 학습 중 평가는 꺼져 있습니다. GPU 점유와 온도는 5초 간격으로 기록합니다.

기존 실험의 `outputs/msrvtt9k_split_training/checkpoint-last.pth`가 있으면 자동으로 선택합니다. 첫 재개 시에는 보관된 6시간 실험의 `outputs/msrvtt9k_train_vram_20261107_054714/checkpoint-epoch2.pth`에서 복원할 수 있습니다. 다른 체크포인트에서 학습하려면 새 실험 이름과 `--resume 경로`를 지정합니다.

기존 6시간 체크포인트에는 당시 셔플과 난수 상태가 없습니다. 따라서 첫 재개부터 seed 24에 따른 epoch별 셔플과 샘플별 증강 규칙을 적용합니다. 중단된 2번째 epoch의 17,216개 완료 배치 다음 위치부터 진행하며, 첫 재개 이후 데이터 순서는 이전 6시간 실행의 순서와 달라질 수 있습니다.

새 체크포인트에는 다음 배치 위치, 실제 셔플 순열, Python·NumPy·PyTorch CPU·CUDA 난수 상태, 모델·optimizer·학습률 scheduler를 저장합니다. 데이터 로더가 미리 읽은 배치는 완료 위치에 포함하지 않습니다. 동일 환경에서 이후 세션을 재개하면 다음 샘플과 dropout·증강을 이어갈 수 있습니다.

최신 요약은 실험 폴더의 `training_profile.json`과 `monitor_report.json`에 있습니다. 이전 실행의 로그와 CSV는 유지하며, 추가 실행의 기록은 해당 폴더 아래 `sessions`에 저장됩니다.

실행 예정 명령과 체크포인트 경로만 확인할 때는 다음 명령을 사용합니다.

```powershell
.\.venv\Scripts\python.exe run_training_session.py --hours 7 --dry-run
```

재개 검증은 다음 명령으로 실행할 수 있습니다.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

실제 X-Pool GPU에서도 4스텝 연속 실행과 2스텝 뒤 재개한 2스텝 실행의 모델 가중치, optimizer, scheduler, 난수와 셔플 상태가 모두 비트 단위로 일치했습니다. 이 비교 결과는 `outputs/resume_gpu_verification.json`에 있습니다.
