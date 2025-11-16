"""
Simple HLT Classifier for B-tagging
이 파일은 입자 물리학에서 사용하는 간단한 분류 모델입니다.
주어진 제트(jet) 데이터를 보고 그 제트가 어떤 종류의 입자에서 나왔는지 구분합니다.
주요 목표: b 제트, c 제트, light 제트를 구분하는 것
(b와 c는 무거운 쿼크, light는 가벼운 쿼크)
"""
import torch                    # 딥러닝 프레임워크 PyTorch
import torch.nn as nn           # 신경망 구성 요소들 (레이어, 활성화 함수 등)
import torch.nn.functional as F # 수학적 함수들 (ReLU, softmax 등)
from utils.models.base_model import Classifier_base  # 기본 분류기 클래스
import numpy as np              # 수치 계산 라이브러리
from scipy.special import softmax  # 확률로 변환하는 함수

class SimpleHLTClassifier(Classifier_base):
    """
    간단한 HLT(High Level Trigger) 분류기
    
    이 클래스는 제트 데이터를 입력받아서 그 제트가
    - b 제트 (bottom 쿼크에서 나온 제트)
    - c 제트 (charm 쿼크에서 나온 제트)  
    - light 제트 (가벼운 쿼크에서 나온 제트) 중 어떤 것인지 예측합니다.
    """
    # =========================
    # 모델 설정값들 (상수)
    # =========================
    # 각 jet에서 몇 개의 입자 후보를 볼지 정하는 값
    n_cpf_candidates = 1  # Charged Particle Flow: 전하를 가진 입자 1개만 사용
    n_vtx_candidates = 1  # Vertex: 2차 꼭짓점 정보 1개만 사용
    # 분류할 클래스(카테고리) 정의
    # 각 클래스는 여러 하위 라벨을 포함할 수 있음
    classes = {
        "b": ["label_b", "label_gbb", "label_bb", "label_leptonicb", "label_leptonicbc"],
        # b jet: bottom 쿼크가 포함된 jet들
        "c": ["label_c", "label_gcc", "label_cc"],  
        # c jet: charm 쿼크가 포함된 jet들
        "l": ["label_ud", "label_s"],
        # light jet: 가벼운 쿼크(up, down, strange)가 포함된 jet들
    }

    def __init__(self, config, hidden_dim = 100, **kwargs):
        """
        모델 초기화 함수 (생성자)
        이 함수는 신경망 모델을 만들 때 한 번 실행되며,
        모든 레이어(층)들을 설정합니다.
        Args:
            config: 모델 설정 정보
            hidden_dim: 숨겨진 층의 뉴런 개수 (기본값: 100개)
        """
        # 부모 클래스 초기화 (상속받은 기능들을 사용하기 위해)
        super().__init__(config, **kwargs)
        # 분류할 클래스 개수 계산 (b, c, l → 3개)
        self.num_classes = len(self.classes)
        # 입력 데이터의 크기 정보 가져오기
        # global_dim: jet 전체 특성 개수
        # cpf_dim: 전하 입자 특성 개수  
        # vtx_dim: 꼭짓점 특성 개수
        global_dim, cpf_dim, _, vtx_dim, _ = self.all_model_features_length()  

        # 전체 입력 크기 = 모든 특성들을 합친 크기
        input_dim = global_dim + cpf_dim + vtx_dim
        
        # =========================
        # 신경망 레이어들 정의
        # =========================
        # Linear(선형) 레이어들: 입력을 받아서 다른 크기로 변환
        # 예: Linear(57, 100) → 57개 입력을 100개 출력으로 변환
        self.fc1 = nn.Linear(input_dim, hidden_dim)     # 첫 번째 층: 입력 → 숨겨진 층
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)    # 두 번째 층: 100 → 100
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)    # 세 번째 층: 100 → 100  
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)    # 네 번째 층: 100 → 100
        self.fc5 = nn.Linear(hidden_dim, hidden_dim)    # 다섯 번째 층: 100 → 100

        # 출력 레이어: 최종 예측을 위한 층
        self.output_layer = nn.Linear(hidden_dim, self.num_classes)  # 100 → 3 (b, c, l)

        # =========================
        # 정규화 및 과적합 방지 기법들
        # =========================
        # BatchNorm: 입력 데이터를 정규화해서 학습을 안정화
        self.bn = nn.BatchNorm1d(input_dim)
        # Dropout: 무작위로 일부 뉴런을 끄는 것 (과적합 방지)
        # 0.1 = 10%의 뉴런을 무작위로 끔
        self.dropout = nn.Dropout(0.1)

    def forward(self, inpt):
        """
        순전파 함수: 실제 예측을 수행하는 함수
        이 함수는 입력 데이터를 받아서 신경망의 모든 층을 통과시켜
        최종 예측 결과를 출력합니다.
        데이터 흐름: 입력 → 전처리 → 여러 레이어 → 최종 예측
        Args:
            inpt: 입력 데이터 리스트
                  [global_features, cpf_features, _, vtx_features]
        Returns:
            output: 각 클래스에 대한 예측 점수 (b, c, l 각각의 점수)
        """
        # =========================
        # 1. 입력 데이터 분리하기
        # =========================
        # 입력 데이터를 4개 부분으로 나누기
        global_features, cpf_features, _, vtx_features = inpt[0], inpt[1], inpt[2], inpt[3]
        # global_features: jet 전체의 특성 (예: 에너지, 운동량)
        # cpf_features: 전하를 가진 입자들의 특성
        # vtx_features: 2차 꼭짓점의 특성 (무거운 쿼크의 흔적)
        
        # =========================
        # 2. 데이터 단순화하기
        # =========================
        # 여러 입자 후보 중에서 첫 번째만 사용 (가장 중요한 것)
        cpf_first = cpf_features[:, 0, :]  # 배치 크기 × 26개 특성
        vtx_first = vtx_features[:, 0, :]  # 배치 크기 × 14개 특성
        
        # =========================
        # 3. 모든 특성 합치기
        # =========================
        # 세 종류의 특성을 하나로 연결 (concatenation)
        # 예: [17개] + [26개] + [14개] = [57개] 특성
        x = torch.cat((global_features, cpf_first, vtx_first), dim=1)
        
        # 데이터 정규화: 학습을 안정화하기 위해 데이터 분포를 조정
        x = self.bn(x)
        
        # =========================
        # 4. 신경망 레이어들 통과하기
        # =========================
        # 첫 번째 층 + ReLU 활성화 함수
        # ReLU: 음수는 0으로, 양수는 그대로 두는 함수 (비선형성 추가)
        x = F.relu(self.fc1(x))
        
        # 드롭아웃: 과적합 방지를 위해 일부 뉴런을 무작위로 끔
        x = self.dropout(x)
        
        # 나머지 층들도 ReLU와 함께 통과
        x = F.relu(self.fc2(x))  # 두 번째 층
        x = F.relu(self.fc3(x))  # 세 번째 층
        x = F.relu(self.fc4(x))  # 네 번째 층
        x = F.relu(self.fc5(x))  # 다섯 번째 층
        
        # =========================
        # 5. 최종 예측 출력
        # =========================
        # 마지막 출력 층: 각 클래스(b, c, l)에 대한 점수 계산
        # 높은 점수 = 해당 클래스일 가능성이 높음
        output = self.output_layer(x)  # 크기: [배치_크기, 3]
        
        return output

    def calculate_roc_list(
        self,
        predictions,
        truth,
    ):
        """
        ROC 곡선 계산을 위한 데이터 준비 함수
        ROC(Receiver Operating Characteristic) 곡선은 분류 모델의 성능을 평가하는 방법입니다.
        "얼마나 정확하게 각 클래스를 구분할 수 있는지"를 보여줍니다.
        이 함수는 여러 종류의 비교(b vs c, b vs light 등)를 위한 데이터를 준비합니다.
        Args:
            predictions: 모델이 예측한 확률들 [샘플_수, 3] (각 클래스별 확률)
            truth: 실제 정답 레이블 [샘플_수] (0=b, 1=c, 2=light)
        Returns:
            여러 ROC 곡선을 그리기 위한 데이터들
        """
        # =========================
        # 1. 예측 확률 정규화
        # =========================
        # 예측값들이 확률인지 확인 (모든 클래스 확률의 합이 1인지)
        if np.abs(np.mean(np.sum(predictions, axis=-1)) - 1) > 1e-3:
            # 만약 확률이 아니면 softmax를 사용해서 확률로 변환
            # softmax: 숫자들을 0~1 사이의 확률로 바꾸고, 모든 확률의 합을 1로 만듦
            predictions = softmax(predictions, axis=-1)

        # =========================
        # 2. 실제 정답 레이블 분리
        # =========================
        # 각 제트가 어떤 클래스인지 확인 (True/False 배열로 변환)
        b_jets = truth == 0  # b jet인 것들: [True, False, True, ...]
        c_jets = truth == 1  # c jet인 것들: [False, True, False, ...]
        l_jets = truth == 2  # light jet인 것들: [False, False, True, ...]
        
        # 유효한 제트들 (분류된 제트들의 총합)
        summed_jets = b_jets + c_jets + l_jets

        # =========================
        # 3. 각 클래스별 예측 확률 추출
        # =========================
        b_pred = predictions[:, 0]  # b jet일 확률들
        c_pred = predictions[:, 1]  # c jet일 확률들  
        l_pred = predictions[:, 2]  # light jet일 확률들

        # =========================
        # 4. 판별기(Discriminator) 계산
        # =========================
        # 판별기: 두 클래스를 구분하는 점수
        # 예: b vs light → b_확률 / (b_확률 + light_확률)
        # 1에 가까우면 b일 가능성 높음, 0에 가까우면 light일 가능성 높음
        
        with np.errstate(divide='ignore', invalid='ignore'):  # 0으로 나누기 오류 방지
            # b vs light: b jet과 light jet 구분
            bvsl = np.where((b_pred + l_pred) > 0, (b_pred) / (b_pred + l_pred), -1)
            # b vs c: b jet과 c jet 구분
            bvsc = np.where((b_pred + c_pred) > 0, (b_pred) / (b_pred + c_pred), -1)
            # c vs b: c jet과 b jet 구분 (위의 반대)
            cvsb = np.where((b_pred + c_pred) > 0, (c_pred) / (b_pred + c_pred), -1)
            # c vs light: c jet과 light jet 구분
            cvsl = np.where((l_pred + c_pred) > 0, (c_pred) / (l_pred + c_pred), -1)
            # b vs all: b jet과 모든 다른 jet들 구분
            bvsall = np.where(
                (b_pred + l_pred + c_pred) > 0, (b_pred) / (b_pred + l_pred + c_pred), -1
            )

        # =========================
        # 5. 베토(Veto) 조건 설정
        # =========================
        # 베토: 특정 클래스를 제외하고 평가하는 조건
        # 예: b_veto = "b가 아닌 것들만 고려"
        b_veto = (truth != 0) & (summed_jets != 0)  # b가 아닌 유효한 jet들
        c_veto = (truth != 1) & (summed_jets != 0)  # c가 아닌 유효한 jet들
        bc_veto = (truth != 0) & (truth != 1) & (summed_jets != 0)  # b도 c도 아닌 것들
        l_veto = (truth != 3) & (summed_jets != 0)  # light가 아닌 것들 (주의: 3은 존재하지 않으므로 모든 것)
        no_veto = np.ones(b_veto.shape, dtype=bool)  # 모든 것 포함 (베토 없음)

        # =========================
        # 6. 결과 정리
        # =========================
        # ROC 곡선을 그리기 위한 모든 정보를 리스트로 정리
        labels = ["bvsl", "bvsc", "cvsb", "cvsl", "bvsall"]  # 각 판별기의 이름
        discs = [bvsl, bvsc, cvsb, cvsl, bvsall]  # 판별기 점수들
        vetos = [c_veto, l_veto, l_veto, b_veto, no_veto]  # 각각의 베토 조건
        truths = [b_jets, b_jets, c_jets, c_jets, b_jets]  # 찾고자 하는 클래스
        
        # 그래프 축 라벨들
        xlabels = [
            "b-identification",      # b jet 식별 효율
            "b-identification", 
            "c-identification",      # c jet 식별 효율
            "c-identification",
            "b-identification",
        ]
        ylabels = [
            "light mis-id.",         # light jet 오식별률
            "c mis-id", 
            "b mis-id.", 
            "light mis-id.", 
            "mis-id."               # 전체 오식별률
        ]

        return discs, truths, vetos, labels, xlabels, ylabels