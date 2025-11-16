# 🎯 b-hive 완전 가이드

CMS 실험의 b-tagging 알고리즘 개발을 위한 b-hive 프레임워크 사용법을 단계별로 설명합니다.

---

## 📋 목차

1. [📊 데이터셋 만드는 방법](#1-📊-데이터셋-만드는-방법-datasetconstructortask)
2. [⚖️ Law에 대한 설명](#2-⚖️-law에-대한-설명)
3. [🎓 트레이닝하는 방법](#3-🎓-트레이닝하는-방법-trainingtask)
4. [🧪 테스트하는 방법](#4-🧪-테스트하는-방법-inferencetask)
5. [📈 ROC 커브 그리는 방법](#5-📈-roc-커브-그리는-방법-roccurvetask)
6. [🎯 Working Point 계산하는 방법](#6-🎯-working-point-계산하는-방법)
7. [🔄 전체 워크플로우 요약](#7-🔄-전체-워크플로우-요약)

---

## 1. 📊 데이터셋 만드는 방법 (DatasetConstructorTask)

### 1.1 데이터 준비

```bash
# 훈련 파일을 EOS에서 복사 (필수!)
rsync -vaP /eos/cms/store/group/phys_btag/b-hive/test_files/data/hlt /eos/user/${USER:0:1}/$USER/training-samples
```

**⚠️ 왜 복사가 필요한가?**
- EOS는 분산 파일 시스템으로 접근이 느림
- 직접 EOS에서 읽으면 훈련 속도가 매우 느려짐  
- 로컬 저장소로 복사하면 I/O 성능이 크게 향상됨

### 1.2 파일 리스트 생성

```bash
# 모든 ROOT 파일 찾기
find /eos/user/${USER:0:1}/$USER/training-samples/hlt -type f -name "*.root" > all_files.txt

# 훈련용 파일 (처음 2개)
head -n 2 all_files.txt > training_files.txt

# 테스트용 파일 (마지막 1개)  
tail -n 1 all_files.txt > test_files.txt

# 생성된 파일 확인
echo "Training files:"
cat training_files.txt
echo "Test files:"
cat test_files.txt
```

### 1.3 데이터셋 생성 실행

```bash
law run DatasetConstructorTask \
  --dataset-version tutorial_01 \
  --filelist training_files.txt \
  --chunk-size 30000 \
  --config hlt_run3
```

**📝 파라미터 설명:**
- `--dataset-version`: 데이터셋 버전 태그 (예: tutorial_01)
- `--filelist`: ROOT 파일 경로가 담긴 텍스트 파일
- `--chunk-size`: 한 파일당 저장할 이벤트/제트 수 (30,000 권장)
- `--config`: 사용할 설정 파일 (hlt_run3.yml)

### 1.4 생성된 파일 확인

```bash
# 작업 상태 확인
law run DatasetConstructorTask --dataset-version tutorial_01 --config hlt_run3 --print-status 0

# 생성된 파일들 확인
ls /YOUR_PATH/b-hive/output/DatasetConstructorTask/hlt_run3/tutorial_01/
```

**📂 생성되는 파일들:**
- `file_0.lz4, file_1.lz4, ...`: 압축된 제트 데이터
- `processed_files.txt`: 생성된 lz4 파일 목록
- `histogram.npy`: 특성 분포 히스토그램  
- `weights.json`: 클래스 가중치 정보

---

## 2. ⚖️ Law에 대한 설명

### 2.1 Law란 무엇인가?

**Law (Luigi Analysis Workflows)**는 복잡한 데이터 분석 파이프라인을 관리하는 프레임워크입니다.

**🔑 핵심 개념:**
- **Task (작업)**: 하나의 처리 단위 (예: 데이터셋 생성, 훈련, 평가)
- **Workflow (워크플로우)**: 의존성을 가진 작업들의 집합
- **DAG (Directed Acyclic Graph)**: 작업 간 의존성을 나타내는 방향성 비순환 그래프

### 2.2 Law의 장점

```python
# 예시: ROC 곡선을 그리려고 하면
law run ROCCurveTask --training-version tutorial_01 --model-name DeepJetHLT

# Law가 자동으로 다음 순서를 실행:
# 1. DatasetConstructorTask (데이터셋이 없으면)
# 2. TrainingTask (훈련된 모델이 없으면)
# 3. InferenceTask (예측 결과가 없으면)
# 4. ROCCurveTask (최종 목표)
```

**✨ 주요 장점:**
- **자동 의존성 관리**: 필요한 작업만 순서대로 실행
- **중복 작업 방지**: 이미 완료된 작업은 건너뜀
- **병렬 처리**: 독립적인 작업들을 동시 실행
- **재현 가능성**: 동일한 파라미터로 동일한 결과 보장

### 2.3 주요 Law 명령어

```bash
# 모든 사용 가능한 작업 확인
law index --verbose

# 작업 의존성 트리 확인
law run ROCCurveTask --print-status -1 [다른 파라미터들]

# 출력 파일 경로 확인
law run TrainingTask --print-output 0 [파라미터들]

# 이전 결과 삭제 후 재실행
law run TrainingTask --remove-output 0,a,y [파라미터들]
```

### 2.4 b-hive의 Law Tasks

```mermaid
graph TD
    A[DatasetConstructorTask] --> B[TrainingTask]
    B --> C[InferenceTask]
    C --> D[ROCCurveTask]
    D --> E[WorkingPointTask]
    
    A --> |테스트 데이터| C
```

**📋 각 Task의 역할:**
- `DatasetConstructorTask`: ROOT 파일 → 압축된 훈련 데이터 변환
- `TrainingTask`: 신경망 모델 훈련
- `InferenceTask`: 훈련된 모델로 예측 수행
- `ROCCurveTask`: ROC 곡선 및 AUC 계산
- `WorkingPointTask`: 특정 효율에서의 동작점 계산

---

## 3. 🎓 트레이닝하는 방법 (TrainingTask)

### 3.1 기본 훈련 실행

```bash
law run TrainingTask \
  --training-version tutorial_training_01 \
  --dataset-version tutorial_01 \
  --config hlt_run3 \
  --model-name DeepJetHLT \
  --epochs 3
```

### 3.2 주요 파라미터 설명

| 파라미터 | 설명 | 예시 값 |
|---------|------|---------|
| `--training-version` | 훈련 버전 태그 | tutorial_training_01 |
| `--dataset-version` | 사용할 데이터셋 버전 | tutorial_01 |
| `--model-name` | 사용할 모델 | DeepJetHLT, SimpleHLTClassifier |
| `--epochs` | 훈련 에포크 수 | 3, 10, 50 |
| `--batch-size` | 배치 크기 | 1000 (기본값) |
| `--learning-rate` | 학습률 | 0.001 (기본값) |
| `--loss-weighting` | 클래스 불균형 해결용 가중치 | True/False |

### 3.3 훈련 로그 해석

```
Loading Dataset
#Train files: 2          # 훈련 파일 수
#Val files: 1           # 검증 파일 수
chunk_sizes: [30000 30000 19499]  # 각 파일의 제트 수

Using weighted sampling  # 클래스 불균형 해결
Estimated number of jets/events in training: 22,528
Estimated number of jets/events in validation: 7,168

Model: DeepJetHLT       # 사용된 모델
Total number of parameters: 251,722  # 모델 파라미터 수

# 에포크별 훈련 진행상황
Epoch 1 of 3
Average loss: 1.5810     # 훈련 손실 ⬇️ 감소해야 함
Average accuracy: 46.62  # 훈련 정확도 ⬆️ 증가해야 함
Validation loss: 1.3977  # 검증 손실 ⬇️ 감소해야 함
Validation accuracy: 67.24  # 검증 정확도 ⬆️ 증가해야 함
```

### 3.4 고급 훈련 옵션

```bash
# 클래스 불균형 해결을 위한 손실 가중치 사용
law run TrainingTask \
  --loss-weighting True \
  --training-version tutorial_training_01 \
  --dataset-version tutorial_01 \
  --config hlt_run3 \
  --model-name DeepJetHLT \
  --epochs 10

# GPU 사용 (CERN lxplus GPU 노드에서)
law run TrainingTask \
  --n-threads 4 \
  --batch-size 2000 \
  --learning-rate 0.002 \
  [다른 파라미터들]
```

**🔧 훈련 최적화 팁:**
- **클래스 불균형**: `--loss-weighting True` 사용
- **GPU 가속**: lxplus GPU 노드 사용
- **배치 크기**: GPU 메모리에 맞게 조정 (2000~4000)
- **학습률**: 너무 높으면 발산, 너무 낮으면 수렴 느림

---

## 4. 🧪 테스트하는 방법 (InferenceTask)

### 4.1 자동 추론 실행

```bash
# ROC 곡선 작업을 실행하면 자동으로 InferenceTask가 실행됨
law run ROCCurveTask \
  --training-version tutorial_training_01 \
  --dataset-version tutorial_01 \
  --test-filelist test_files.txt \
  --test-dataset-version tutorial_test_files_01 \
  --config hlt_run3 \
  --model-name DeepJetHLT \
  --epochs 3
```

### 4.2 수동 추론 실행

```bash
law run InferenceTask \
  --training-version tutorial_training_01 \
  --dataset-version tutorial_01 \
  --test-dataset-version tutorial_test_files_01 \
  --config hlt_run3 \
  --model-name DeepJetHLT \
  --epochs 3
```

### 4.3 생성되는 출력 파일들

```
InferenceTask/
├── prediction.npy    # 모델 예측 확률 [N_jets, N_classes]
├── truth.npy         # 실제 정답 레이블 [N_jets]  
├── process.npy       # 물리 프로세스 정보 [N_jets]
├── kinematics.npy    # 운동학적 변수들 [N_jets, N_kinematics]
└── inference_time.npy # 추론 소요 시간
```

**📊 파일 내용 설명:**
- `prediction.npy`: 각 제트가 b/c/light/gluon일 확률
- `truth.npy`: 실제 정답 (0=b, 1=c, 2=uds, 3=g, 4=taup, 5=taum)
- `process.npy`: 물리 프로세스 (TT, QCD 등)
- `kinematics.npy`: pt, eta, phi 등 운동학 변수

### 4.4 테스트 데이터 준비

```bash
# 테스트용 데이터셋도 별도로 생성 필요
law run DatasetConstructorTask \
  --dataset-version tutorial_test_files_01 \
  --filelist test_files.txt \
  --chunk-size 30000 \
  --config hlt_run3
```

---

## 5. 📈 ROC 커브 그리는 방법 (ROCCurveTask)

### 5.1 ROC 곡선 생성

```bash
law run ROCCurveTask \
  --training-version tutorial_training_01 \
  --dataset-version tutorial_01 \
  --test-dataset-version tutorial_test_files_01 \
  --config hlt_run3 \
  --model-name DeepJetHLT \
  --epochs 3
```

### 5.2 생성되는 ROC 파일들

```
ROCCurveTask/
├── AUC_TT_all.npy           # 모든 판별기의 AUC 값
├── roc_TT_bvsl.npy/.pdf/.png  # b vs light ROC
├── roc_TT_bvsc.npy/.pdf/.png  # b vs c ROC  
├── roc_TT_cvsb.npy/.pdf/.png  # c vs b ROC
├── roc_TT_cvsl.npy/.pdf/.png  # c vs light ROC
├── roc_TT_bvsall.npy/.pdf/.png # b vs all ROC
└── roc_TT_uds_vs_g.npy/.pdf/.png # uds vs gluon ROC
```

### 5.3 ROC 곡선 해석

**🔍 주요 판별기들:**

| 판별기 | 의미 | 중요도 |
|--------|------|--------|
| `bvsl` | **b vs light** | ⭐⭐⭐ 가장 중요한 b-tagging 성능 지표 |
| `bvsc` | **b vs c** | ⭐⭐ heavy flavor 구분 성능 |
| `cvsb` | **c vs b** | ⭐⭐ c-tagging 성능 |
| `cvsl` | **c vs light** | ⭐⭐ c-tagging vs 배경 |
| `bvsall` | **b vs 모든 다른 클래스** | ⭐⭐⭐ 전체 b-tagging 성능 |
| `uds_vs_g` | **uds vs gluon** | ⭐ light flavor 내부 구분 |

**📏 성능 평가 기준:**
- **AUC > 0.9**: 우수한 성능
- **AUC 0.8-0.9**: 양호한 성능  
- **AUC 0.7-0.8**: 보통 성능
- **AUC < 0.7**: 개선 필요

### 5.4 ROC 곡선 비교 스크립트

```python
import numpy as np
import matplotlib.pyplot as plt
import mplhep as hep
import os

hep.style.use('CMS')

# 기본 경로 설정
base_path = '/YOUR/PATH/b-hive/output'

# 두 모델의 ROC 데이터 로드
HLT_path = os.path.join(base_path, 
    'ROCCurveTask/hlt_run3/tutorial_01/tutorial_test_files_01/tutorial_training_01/DeepJetHLT/epochs_3/nominal/test_attack_nominal/roc_TT_bvsl.npy')
custom_path = os.path.join(base_path,
    'ROCCurveTask/hlt_run3/tutorial_01/tutorial_test_files_01/tutorial_training_01/DeepJetHLT_custom/epochs_3/nominal/test_attack_nominal/roc_TT_bvsl.npy')

# AUC 데이터 로드
AUC_HLT_path = HLT_path.replace('roc_TT_bvsl.npy', 'AUC_TT_all.npy')
AUC_custom_path = custom_path.replace('roc_TT_bvsl.npy', 'AUC_TT_all.npy')

# 데이터 로드
HLT_roc = np.load(HLT_path)
custom_roc = np.load(custom_path)
AUC_HLT = np.load(AUC_HLT_path, allow_pickle=True).item()
AUC_custom = np.load(AUC_custom_path, allow_pickle=True).item()

# ROC 곡선 플롯
plt.figure(figsize=(12,12))
plt.plot(HLT_roc[1], HLT_roc[0], 
         label=f'DeepJet HLT, AUC={AUC_HLT["bvsl"]:.3f}', 
         color='tab:blue', linewidth=2)
plt.plot(custom_roc[1], custom_roc[0], 
         label=f'Custom DeepJet HLT, AUC={AUC_custom["bvsl"]:.3f}', 
         color='tab:orange', linewidth=2)

plt.xlabel('b-identification efficiency')
plt.ylabel('light mis-identification rate')
plt.yscale('log')
plt.xlim(0.2, 1.0)
plt.ylim(1e-4, 1.0)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
hep.cms.label(llabel='Private Work (Simulation)', loc=0, com=13.6)
plt.tight_layout()
plt.savefig('roc_comparison.pdf', dpi=300, bbox_inches='tight')
plt.show()

# AUC 값 출력
print("🎯 AUC 성능 비교:")
print(f"DeepJet HLT:        {AUC_HLT['bvsl']:.4f}")
print(f"Custom DeepJet HLT: {AUC_custom['bvsl']:.4f}")
print(f"성능 차이:          {AUC_HLT['bvsl'] - AUC_custom['bvsl']:.4f}")
```

---

## 6. 🎯 Working Point 계산하는 방법

### 6.1 Working Point Task 실행

```bash
law run WorkingPointTask \
  --training-version tutorial_training_01 \
  --dataset-version tutorial_01 \
  --test-dataset-version tutorial_test_files_01 \
  --config hlt_run3 \
  --model-name DeepJetHLT \
  --epochs 3
```

### 6.2 Working Point란?

**Working Point**는 특정 성능 기준에서의 모델 동작 지점입니다.

**📊 Working Point 예시:**

| WP | b-jet 효율 | c-jet 오식별률 | light-jet 오식별률 | 사용 목적 |
|----|------------|---------------|-------------------|-----------|
| **Loose** | 85% | ~15% | ~10% | 높은 효율이 필요한 분석 |
| **Medium** | 70% | ~5% | ~1% | 표준 b-tagging |
| **Tight** | 50% | ~1% | ~0.1% | 순도가 중요한 분석 |

### 6.3 Working Point 설정 방법

```yaml
# config 파일에서 working point 정의
working_points:
  loose:
    b_efficiency: 0.85    # 85% b-jet 효율
    description: "High efficiency for inclusive analyses"
  medium:
    b_efficiency: 0.70    # 70% b-jet 효율  
    description: "Standard b-tagging working point"
  tight:
    b_efficiency: 0.50    # 50% b-jet 효율
    description: "High purity for precision measurements"
```

### 6.4 Working Point 결과 해석

```python
import numpy as np
import matplotlib.pyplot as plt

# Working Point 결과 파일 로드
wp_results = np.load('WorkingPointTask/.../working_points.npy', allow_pickle=True).item()

print("🎯 Working Point 결과:")
print("=" * 80)
print(f"{'WP Name':<10} {'b-eff':<8} {'c-misid':<10} {'l-misid':<10} {'Threshold':<12}")
print("-" * 80)

for wp_name, wp_data in wp_results.items():
    print(f"{wp_name:<10} {wp_data['b_efficiency']:<8.3f} "
          f"{wp_data['c_misid_rate']:<10.4f} {wp_data['light_misid_rate']:<10.4f} "
          f"{wp_data['threshold']:<12.4f}")

# Working Point 시각화
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# 효율 vs 오식별률
wp_names = list(wp_results.keys())
b_effs = [wp_results[wp]['b_efficiency'] for wp in wp_names]
c_misids = [wp_results[wp]['c_misid_rate'] for wp in wp_names] 
l_misids = [wp_results[wp]['light_misid_rate'] for wp in wp_names]

ax1.scatter(b_effs, c_misids, label='c-jet mis-id', s=100, alpha=0.7)
ax1.scatter(b_effs, l_misids, label='light-jet mis-id', s=100, alpha=0.7)
ax1.set_xlabel('b-jet efficiency')
ax1.set_ylabel('Mis-identification rate')
ax1.set_yscale('log')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_title('Working Point Performance')

# 임계값 분포
thresholds = [wp_results[wp]['threshold'] for wp in wp_names]
ax2.bar(wp_names, thresholds, alpha=0.7)
ax2.set_ylabel('Discriminator Threshold')
ax2.set_title('Working Point Thresholds')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('working_points_analysis.pdf', dpi=300, bbox_inches='tight')
plt.show()
```

### 6.5 Working Point 활용

**🔧 실제 분석에서의 사용:**

```python
# Working Point를 이용한 제트 선별
def apply_working_point(predictions, wp_threshold):
    """Working Point 임계값을 적용하여 b-jet 선별"""
    b_scores = predictions[:, 0]  # b-jet 점수
    is_b_tagged = b_scores > wp_threshold
    return is_b_tagged

# 예시: Medium WP 적용
medium_threshold = wp_results['medium']['threshold']
b_tagged_jets = apply_working_point(predictions, medium_threshold)

print(f"Medium WP 임계값: {medium_threshold:.4f}")
print(f"선별된 b-jet 개수: {np.sum(b_tagged_jets)}")
print(f"전체 제트 대비 비율: {np.mean(b_tagged_jets):.3f}")
```

---

## 7. 🔄 전체 워크플로우 요약

### 7.1 환경 설정

```bash
# b-hive 환경 활성화
source /eos/user/u/uwillems/miniforge3/bin/activate
conda activate b_hive

# b-hive 설정
cd /path/to/b-hive
source setup.sh
law index
```

### 7.2 데이터 준비

```bash
# 훈련 데이터 복사 (432MB, 충분한 공간 확보 필요)
rsync -vaP /eos/cms/store/group/phys_btag/b-hive/test_files/data/hlt /eos/user/${USER:0:1}/$USER/training-samples

# 파일 리스트 생성
find /eos/user/${USER:0:1}/$USER/training-samples/hlt -type f -name "*.root" > all_files.txt
head -n 2 all_files.txt > training_files.txt
tail -n 1 all_files.txt > test_files.txt
```

### 7.3 한 번에 전체 파이프라인 실행

```bash
# 🚀 마법의 한 줄 명령어 - 모든 작업을 자동으로 수행!
law run WorkingPointTask \
  --training-version tutorial_training_01 \
  --dataset-version tutorial_01 \
  --test-dataset-version tutorial_test_files_01 \
  --filelist training_files.txt \
  --test-filelist test_files.txt \
  --config hlt_run3 \
  --model-name DeepJetHLT \
  --epochs 3 \
  --batch-size 1000 \
  --learning-rate 0.001
```

**✨ 이 명령 하나로 실행되는 작업들:**

1. **DatasetConstructorTask** (훈련 데이터)
2. **DatasetConstructorTask** (테스트 데이터)  
3. **TrainingTask** (모델 훈련)
4. **InferenceTask** (모델 예측)
5. **ROCCurveTask** (ROC 곡선 생성)
6. **WorkingPointTask** (Working Point 계산)

### 7.4 단계별 실행 (디버깅용)

```bash
# 1단계: 훈련 데이터셋 생성
law run DatasetConstructorTask \
  --dataset-version tutorial_01 \
  --filelist training_files.txt \
  --config hlt_run3

# 2단계: 모델 훈련
law run TrainingTask \
  --training-version tutorial_training_01 \
  --dataset-version tutorial_01 \
  --config hlt_run3 \
  --model-name DeepJetHLT \
  --epochs 3

# 3단계: 테스트 데이터셋 생성 + 추론 + ROC + WP
law run WorkingPointTask \
  --training-version tutorial_training_01 \
  --dataset-version tutorial_01 \
  --test-dataset-version tutorial_test_files_01 \
  --test-filelist test_files.txt \
  --config hlt_run3 \
  --model-name DeepJetHLT \
  --epochs 3
```

### 7.5 결과 확인

```bash
# 전체 작업 상태 확인
law run WorkingPointTask --print-status -1 [파라미터들]

# 각 단계별 출력 확인
echo "📊 데이터셋 결과:"
ls output/DatasetConstructorTask/hlt_run3/tutorial_01/

echo "🎓 훈련 결과:"
ls output/TrainingTask/hlt_run3/tutorial_01/tutorial_training_01/DeepJetHLT/epochs_3/nominal/

echo "📈 ROC 곡선 결과:"
ls output/ROCCurveTask/hlt_run3/tutorial_01/tutorial_test_files_01/tutorial_training_01/DeepJetHLT/epochs_3/nominal/test_attack_nominal/

echo "🎯 Working Point 결과:"
ls output/WorkingPointTask/hlt_run3/tutorial_01/tutorial_test_files_01/tutorial_training_01/DeepJetHLT/epochs_3/nominal/test_attack_nominal/
```

---

## 📚 추가 자료 및 팁

### 🔧 문제 해결

**자주 발생하는 문제들:**

1. **메모리 부족 오류**
   ```bash
   # 배치 크기 줄이기
   --batch-size 500
   ```

2. **파일 경로 오류**
   ```bash
   # 절대 경로 사용
   --filelist /full/path/to/training_files.txt
   ```

3. **권한 오류**  
   ```bash
   # 출력 디렉토리 권한 확인
   chmod 755 /path/to/output/directory
   ```

### 🚀 성능 최적화

```bash
# GPU 사용 (lxplus GPU 노드)
--n-threads 4 --batch-size 2000

# 병렬 처리 (다중 CPU)  
--coffea-worker 32

# 클래스 불균형 해결
--loss-weighting True
```

### 📖 유용한 명령어 모음

```bash
# Law 상태 모니터링
watch "law run [TaskName] --print-status 0 [params]"

# 디스크 사용량 확인
du -sh output/

# 로그 파일 실시간 모니터링  
tail -f /path/to/logfile

# 작업 중단 및 정리
pkill -f "law run"
law run [TaskName] --remove-output 0,a [params]
```

---

## 🎉 마무리

이 가이드를 통해 b-hive 프레임워크의 전체 워크플로우를 이해하고 실제로 b-tagging 모델을 훈련하고 평가할 수 있게 되었습니다!

**🔑 핵심 포인트:**
- **Law**는 복잡한 ML 파이프라인을 자동으로 관리
- **한 번의 명령**으로 전체 워크플로우 실행 가능
- **모듈화된 설계**로 각 단계를 독립적으로 실행/디버깅 가능
- **재현 가능한 결과**로 과학적 연구에 적합

**🚀 다음 단계:**
- 커스텀 모델 개발 (DeepJetHLT_custom)
- Global features 추가 (DeepJetHLTwithGlobal)  
- 다양한 설정으로 성능 비교
- 실제 물리 분석에 적용

---

*Made with ❤️ for CMS b-tagging community*

**📧 문의사항:** b-hive-contact  
**💬 토론:** CMS BTV mattermost channel  
**📖 문서:** [b-hive GitLab Repository](https://gitlab.cern.ch/cms-btv/b-hive)
