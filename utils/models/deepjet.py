"""
DeepJet 모델 구현 모음

이 파일은 CMS 실험에서 사용하는 DeepJet 기반의 다양한 b-tagging 모델들을 포함합니다.

DeepJet이란?
- 딥러닝 기반의 b-tagging 알고리즘
- LSTM(순환 신경망)과 완전연결층을 결합
- 제트 내 입자들의 순서 정보를 활용
- 현재 CMS에서 표준으로 사용하는 고성능 b-tagger

모델 종류:
1. DeepJet: 원본 모델 (오프라인 분석용)
2. DeepJetHLT: HLT(실시간 트리거)용 경량 버전  
3. MoDJet: Moment 기반 특성 사용 버전
4. DeepJetHLT_custom: 커스터마이징된 HLT 버전
5. DeepJetHLTwithGlobal: Global 특성 포함 HLT 버전

아키텍처 특징:
- 입자별 LSTM: 각 입자 종류(cpf, npf, vtx)를 독립적으로 처리
- 순서 뒤집기: torch.flip으로 시퀀스 역순 처리 (실험적 기법)
- 배치 정규화: 학습 안정화
- 드롭아웃: 과적합 방지
"""

# 수치 계산 및 딥러닝 프레임워크
import numpy as np           # 수치 계산 
import torch                 # PyTorch 딥러닝 프레임워크
import torch.nn as nn        # 신경망 모듈들 (LSTM, Linear 등)
from scipy.special import softmax  # 확률 변환 함수

# b-hive 프레임워크 구성요소
from utils.models.base_model import Classifier_base  # 모든 분류기의 기본 클래스
from utils.models.helpers import (
    DenseClassifier,      # 완전연결층 모듈
    InputProcess,         # 입력 전처리 (전체 버전)
    InputProcess_HLT,     # 입력 전처리 (HLT 버전) 
    MoDDenseClassifier,   # Moment-based 완전연결층
    MoDInputProcess,      # Moment-based 입력 전처리
)

# 진행률 표시 및 시각화
from rich.progress import (
    BarColumn,           # 진행률 바
    Progress,            # 진행률 객체
    TaskProgressColumn,  # 작업 진행률
    TextColumn,          # 텍스트 컬럼
    TimeElapsedColumn,   # 경과 시간
    TimeRemainingColumn, # 남은 시간
)
from tqdm import tqdm                              # 간단한 진행률 바
from utils.plotting.termplot import terminal_roc  # 터미널에서 ROC 곡선 그리기

# PyTorch 멀티프로세싱 설정 (메모리 공유 방식)
torch.multiprocessing.set_sharing_strategy("file_system")

class DeepJet(Classifier_base):
    """
    원본 DeepJet 모델: 오프라인 분석용 고성능 b-tagger
    
    이 클래스는 CMS 실험에서 표준으로 사용하는 DeepJet 알고리즘을 구현합니다.
    
    아키텍처:
    1. 입력 전처리: 각 입자 종류별로 완전연결층을 통과
    2. LSTM 처리: cpf, npf, vtx 각각에 대해 독립적인 LSTM
    3. 특성 결합: 모든 LSTM 출력과 global 특성을 연결  
    4. 분류: 완전연결층을 통해 최종 클래스 확률 출력
    
    특징:
    - 세 종류의 입자 정보를 모두 사용 (cpf + npf + vtx)
    - 높은 정확도를 위해 복잡한 구조 사용
    - 오프라인 분석에서 최고 성능 달성
    """
    
    # =========================
    # 클래스 정의 및 매핑
    # =========================
    
    # 모델이 분류할 클래스들과 config 파일의 라벨들을 연결
    # 여러 하위 라벨들을 하나의 클래스로 그룹화
    classes = {
        "b": ["isB"],                                    # 기본 b 제트
        "bb": ["isBB", "isGBB"],                        # bb 쌍 제트 (GSP 포함)
        "leptonicB": ["isLeptonicB", "isLeptonicB_C"],  # 렙톤 붕괴 b 제트
        "c": ["isC", "isCC", "isGCC"],                  # c 제트들 (GSP 포함)
        "uds": ["isUD", "isS"],                         # 가벼운 쿼크 제트
        "g": ["isG"],                                   # 글루온 제트
    }

    # =========================
    # 정수형 특성 정의
    # =========================
    
    # 이 특성들은 정수값을 가지므로 adversarial attack 시 변경하지 않아야 함
    # 예: 트랙 개수, 히트 개수 등은 자연수여야 함
    integer_features = {
        "global_features": [
            "n_Cpfcand", "nCpfcan",           # 전하 입자 후보 개수
            "n_Npfcand", "nNpfcan",           # 중성 입자 후보 개수  
            "nsv", "npv",                     # 2차 꼭짓점, 1차 꼭짓점 개수
            "TagVarCSV_vertexCategory",       # 꼭짓점 카테고리 (정수 레이블)
            "TagVarCSV_jetNSelectedTracks",   # 선택된 트랙 개수
            "TagVarCSV_jetNTracksEtaRel"      # EtaRel 트랙 개수
        ],
        "cpf_candidates": [
            "Cpfcan_VTX_ass",        # 꼭짓점 연관성 (0 or 1)
            "Cpfcan_puppiw",         # PUPPI 가중치 (정수화된 값)
            "Cpfcan_chi2",           # 카이제곱 (정수 범주)
            "Cpfcan_quality"         # 품질 점수 (정수 등급)
        ],
        "npf_candidates": [
            "Npfcan_isGamma",        # 광자 여부 (0 or 1)
            "Npfcan_HadFrac",        # 강입자 비율 (정수화된 값)
            "Npfcan_puppiw"          # PUPPI 가중치
        ],
        "vtx_features": [
            "sv_ntracks"             # 2차 꼭짓점 트랙 개수
        ]
    }

    def __init__(self,
                 config,
                 cpf_conv = [64, 32, 32, 8],
                 npf_conv = [32, 16, 4], 
                 vtx_conv = [64, 32, 32, 8],
                 n_layers_lstm = 1,
                 lstm_dim = [150, 50, 50],
                 dense_clas_dim = [200, 100, 100, 100, 100, 100, 100, 100, 100],
                 **kwargs
        ):
        """
        DeepJet 모델 초기화
        
        Args:
            config: 모델 설정 객체 (특성 리스트, 클래스 정보 등 포함)
            cpf_conv: CPF 입자의 완전연결층 크기 [64→32→32→8]
            npf_conv: NPF 입자의 완전연결층 크기 [32→16→4]  
            vtx_conv: 꼭짓점의 완전연결층 크기 [64→32→32→8]
            n_layers_lstm: LSTM 층의 개수 (기본값: 1)
            lstm_dim: 각 LSTM의 hidden state 크기 [cpf:150, npf:50, vtx:50]
            dense_clas_dim: 최종 분류기의 완전연결층 크기들
        """
        
        # 부모 클래스(Classifier_base) 초기화
        super().__init__(config, **kwargs)

        # =========================
        # 입력 차원 정보 가져오기
        # =========================
        
        # config에서 각 특성 그룹의 차원 정보를 계산
        global_dim, cpf_dim, npf_dim, vtx_dim, _ = self.all_model_features_length()  
        
        # 각 입자 종류별 완전연결층 구조 정의
        # [입력_차원] + [중간_층들] 형태로 구성
        cpf_conv = [cpf_dim] + cpf_conv     # 예: [26] + [64,32,32,8] = [26,64,32,32,8]
        npf_conv = [npf_dim] + npf_conv     # 예: [8] + [32,16,4] = [8,32,16,4]  
        vtx_conv = [vtx_dim] + vtx_conv     # 예: [14] + [64,32,32,8] = [14,64,32,32,8]
        
        # =========================
        # 입력 전처리 모듈
        # =========================
        
        # 각 입자 종류별로 독립적인 완전연결층을 적용
        # 원시 특성들을 LSTM이 처리하기 좋은 형태로 변환
        self.InputProcess = InputProcess(cpf_conv, npf_conv, vtx_conv)

        # =========================
        # 최종 분류기 구조 정의
        # =========================
        
        # 모든 LSTM 출력 + global 특성을 결합한 크기 계산
        # sum(lstm_dim) = 150+50+50 = 250, global_dim = 17 → 267차원
        dense_clas_dim_full = [sum(lstm_dim) + global_dim] + dense_clas_dim
        self.DenseClassifier = DenseClassifier(dense_clas_dim_full)

        # =========================
        # 배치 정규화 레이어들
        # =========================
        
        # Global 특성용 배치 정규화 (학습 안정화)
        self.global_bn = torch.nn.BatchNorm1d(global_dim, eps=0.001, momentum=0.6)
        
        # =========================
        # LSTM 레이어들 (핵심 아키텍처!)
        # =========================
        
        # 각 입자 종류별로 독립적인 LSTM 사용
        # 시퀀스 정보를 학습하여 입자 간의 상관관계 포착
        
        self.cpf_lstm = torch.nn.LSTM(
            input_size=cpf_conv[-1],      # 입력 크기: 8 (완전연결층 마지막 출력)
            hidden_size=lstm_dim[0],      # 은닉 상태 크기: 150
            num_layers=n_layers_lstm,     # LSTM 층 개수: 1
            batch_first=True              # 배치가 첫 번째 차원
        )
        self.npf_lstm = torch.nn.LSTM(
            input_size=npf_conv[-1], hidden_size=lstm_dim[1],  num_layers=n_layers_lstm, batch_first=True
        )
        self.vtx_lstm = torch.nn.LSTM(
            input_size=vtx_conv[-1], hidden_size=lstm_dim[2],  num_layers=n_layers_lstm, batch_first=True
        )

        # =========================
        # LSTM 출력용 배치 정규화
        # =========================
        
        self.cpf_bn = torch.nn.BatchNorm1d(lstm_dim[0], eps=0.001, momentum=0.6)
        self.npf_bn = torch.nn.BatchNorm1d(lstm_dim[1], eps=0.001, momentum=0.6)
        self.vtx_bn = torch.nn.BatchNorm1d(lstm_dim[2], eps=0.001, momentum=0.6)

        # =========================
        # 드롭아웃 (과적합 방지)
        # =========================
        
        self.cpf_dropout = torch.nn.Dropout(0.1)  # 10% 뉴런을 무작위로 끔
        self.npf_dropout = torch.nn.Dropout(0.1)
        self.vtx_dropout = torch.nn.Dropout(0.1)

        # =========================
        # 최종 출력 레이어
        # =========================
        
        # 100차원(DenseClassifier 출력) → 클래스 개수 (6개)
        self.Linear = nn.Linear(100, len(self.classes))
        
    def forward(self, inpt):
        """
        순전파: 입력 데이터를 받아서 클래스 확률을 예측
        
        데이터 흐름:
        1. 입력 분리: [global, cpf, npf, vtx] → 각각의 텐서로 분리
        2. 전처리: 각 입자 종류별로 완전연결층 통과
        3. LSTM 처리: 시퀀스 정보 학습 (순서 뒤집기 포함)
        4. 특성 결합: 모든 출력을 하나로 연결
        5. 분류: 최종 완전연결층으로 클래스 확률 계산
        
        Args:
            inpt: 입력 데이터 리스트 [global_features, cpf_features, npf_features, vtx_features]
                - global_features: [batch_size, global_dim] 제트 전체 특성
                - cpf_features: [batch_size, n_cpf, cpf_dim] 전하 입자들
                - npf_features: [batch_size, n_npf, npf_dim] 중성 입자들  
                - vtx_features: [batch_size, n_vtx, vtx_dim] 2차 꼭짓점들
                
        Returns:
            output: [batch_size, n_classes] 각 클래스에 대한 로그 확률
        """
        
        # =========================
        # 1. 입력 데이터 분리
        # =========================
        
        global_features, cpf_features, npf_features, vtx_features = inpt[0], inpt[1], inpt[2], inpt[3]
        
        # =========================
        # 2. Global 특성 정규화
        # =========================
        
        # 제트 전체 특성에 배치 정규화 적용
        # 학습을 안정화하고 내부 공변량 변화(Internal Covariate Shift) 감소
        global_features = self.global_bn(global_features)
        
        # =========================  
        # 3. 입자별 전처리 (완전연결층)
        # =========================
        
        # 각 입자 종류별로 독립적인 완전연결층을 통과
        # 원시 특성들을 LSTM에 적합한 표현으로 변환
        cpf, npf, vtx = self.InputProcess(cpf_features, npf_features, vtx_features)
        
        # =========================
        # 4. LSTM 처리 (핵심!)
        # =========================
        
        # CPF (전하 입자) LSTM 처리
        # torch.flip(dims=[1]): 시퀀스를 역순으로 뒤집음 (실험적 기법)
        # 이유: 중요한 입자가 뒤쪽에 있을 수 있어서 역순으로도 학습
        cpf = self.cpf_lstm(torch.flip(cpf, dims=[1]))[0][:, -1]  # 마지막 은닉 상태만 사용
        cpf = self.cpf_dropout(self.cpf_bn(cpf))  # 정규화 + 드롭아웃
            
        # NPF (중성 입자) LSTM 처리  
        npf = self.npf_lstm(torch.flip(npf, dims=[1]))[0][:, -1]
        npf = self.npf_dropout(self.npf_bn(npf))

        # VTX (2차 꼭짓점) LSTM 처리
        vtx = self.vtx_lstm(torch.flip(vtx, dims=[1]))[0][:, -1]
        vtx = self.vtx_dropout(self.vtx_bn(vtx))

        # =========================
        # 5. 모든 특성 결합
        # =========================
        
        # 모든 종류의 특성을 하나의 벡터로 연결
        # 차원: [batch_size, global_dim + cpf_lstm_dim + npf_lstm_dim + vtx_lstm_dim]
        # 예: [batch_size, 17 + 150 + 50 + 50] = [batch_size, 267]
        fts = torch.cat((global_features, cpf, npf, vtx), dim=1)
        
        # =========================
        # 6. 최종 분류
        # =========================
        
        # DenseClassifier: 267차원 → 100차원으로 압축하면서 복잡한 패턴 학습
        fts = self.DenseClassifier(fts)

        # 최종 출력: 100차원 → 클래스 개수(6개)
        # 각 클래스에 대한 로그 확률(logit) 출력
        output = self.Linear(fts)

        return output


class DeepJetHLT(Classifier_base):
    """
    DeepJetHLT: 실시간 트리거용 b-tagging 모델
    
    HLT (High Level Trigger)는 CMS 실험의 실시간 이벤트 선별 시스템입니다.
    이 모델은 DeepJet의 경량화 버전으로 빠른 실시간 처리가 가능합니다.
    
    주요 차이점 (vs DeepJet):
    - NPF 입자 정보 제거: 중성 입자를 사용하지 않음 (계산 속도 향상)
    - Global 특성 제거: 제트 전체 특성 대신 CPF+VTX만 사용
    - 더 많은 클래스: 타우 제트 구분 추가 (taup, taum)
    - HLT 특화 특성: 실시간 처리에 최적화된 변수들 사용
    
    장점:
    - 빠른 추론 속도: 실시간 트리거에서 사용 가능
    - 메모리 효율: 적은 입력 데이터로 동작
    - 안정성: 검증된 특성들만 사용
    
    단점:  
    - 약간 낮은 정확도: 정보 손실로 인한 성능 저하
    - 제한된 특성: NPF, Global 특성의 정보 손실
    """

    # =========================
    # 클래스 정의 (타우 포함)
    # =========================
    
    # HLT에서는 타우 제트도 구분해야 함 (실시간 타우 트리거 때문)
    classes = {
        "b": ["label_b", "label_gbb", "label_bb", "label_leptonicb", "label_leptonicbc"],
        "c": ["label_c", "label_gcc", "label_cc"],
        "uds": ["label_ud", "label_s"],          # up, down, strange 쿼크
        "g": ["label_g"],                        # 글루온
        "taup": ["label_taup"],                  # 양전하 타우
        "taum": ["label_taum"],                  # 음전하 타우
    }
    
    # =========================
    # CPF 특성 정의 (23개)
    # =========================
    
    # 전하를 가진 입자 후보들의 특성
    # b-tagging에 가장 중요한 정보들만 엄선
    cpf_candidates = [
        # 위치 정보
        "jet_pfcand_deta", "jet_pfcand_dphi", "jet_pfcand_eta",
        
        # 에너지 정보 (로그 스케일)
        "jet_pfcand_pt_log", "jet_pfcand_energy_log",
        
        # 전하 및 트랙 품질
        "jet_pfcand_charge", "jet_pfcand_frompv", 
        "jet_pfcand_nlostinnerhits", "jet_pfcand_track_chi2", "jet_pfcand_track_qual",
        
        # Impact Parameter (b-tagging 핵심!)
        "jet_pfcand_dz", "jet_pfcand_dzsig", "jet_pfcand_dxy", "jet_pfcand_dxysig",
        
        # 상대적 특성
        "jet_pfcand_etarel", "jet_pfcand_pperp_ratio", "jet_pfcand_ppara_ratio",
        
        # 제트-트랙 거리 정보
        "jet_pfcand_trackjet_d3d", "jet_pfcand_trackjet_d3dsig", 
        "jet_pfcand_trackjet_dist", "jet_pfcand_trackjet_decayL",
        
        # 검출기 히트 정보
        "jet_pfcand_npixhits", "jet_pfcand_nstriphits",
    ]
    
    # =========================
    # VTX 특성 정의 (11개)
    # =========================
    
    # 2차 꼭짓점 특성들 (b-tagging의 핵심 신호)
    vtx_features = [
        # 위치 정보
        "jet_sv_deta", "jet_sv_dphi", "jet_sv_eta",
        
        # 운동학 정보
        "jet_sv_pt_log", "jet_sv_mass",
        
        # 꼭짓점 품질
        "jet_sv_ntrack", "jet_sv_chi2",
        
        # 비행 거리 (매우 중요!)
        "jet_sv_dxy", "jet_sv_dxysig", "jet_sv_d3d", "jet_sv_d3dsig"
    ]
    
    # =========================
    # 정수형 특성 (HLT 버전)
    # =========================
    
    # 적대적 공격 시 변경하면 안 되는 특성들
    integer_features = {
        "global_features": [
            "jet_elf", "jet_muf", "jet_ncand", "jet_nbhad", "jet_nchad"
        ],
        "cpf_candidates": [
            "jet_pfcand_calofraction", "jet_pfcand_hcalfraction", "jet_pfcand_frompv", 
            "jet_pfcand_id", "jet_pfcand_charge", "jet_pfcand_track_qual", 
            "jet_pfcand_track_chi2", "jet_pfcand_npixhits", "jet_pfcand_nstriphits", 
            "jet_pfcand_nlostinnerhits"
        ],
        "npf_candidates": [],                    # NPF 사용 안 함
        "vtx_features": ["jet_sv_ntrack"],      # 트랙 개수는 정수여야 함
    }

    def __init__(self,
                 config,
                 cpf_conv = [64, 32, 32, 8],
                 vtx_conv = [64, 32, 32, 8],
                 n_layers_lstm = 1,
                 lstm_dim = [150, 50],
                 dense_clas_dim = [200, 100, 100, 100, 100, 100, 100, 100, 100],
                 **kwargs
        ):
        
        super().__init__(config, **kwargs)

        _, cpf_dim, _, vtx_dim, _ = self.all_model_features_length()  
        
        cpf_conv = [cpf_dim] + cpf_conv
        vtx_conv = [vtx_dim] + vtx_conv
        
        self.InputProcess = InputProcess_HLT(cpf_conv, vtx_conv)

        dense_clas_dim_full = [sum(lstm_dim)] + dense_clas_dim
        self.DenseClassifier = DenseClassifier(dense_clas_dim_full)

        self.cpf_lstm = torch.nn.LSTM(
            input_size=cpf_conv[-1], hidden_size=lstm_dim[0], num_layers=n_layers_lstm, batch_first=True
        )
        self.vtx_lstm = torch.nn.LSTM(
            input_size=vtx_conv[-1], hidden_size=lstm_dim[1],  num_layers=n_layers_lstm, batch_first=True
        )

        self.cpf_bn = torch.nn.BatchNorm1d(lstm_dim[0], eps=0.001, momentum=0.6)
        self.vtx_bn = torch.nn.BatchNorm1d(lstm_dim[1], eps=0.001, momentum=0.6)

        self.cpf_dropout = nn.Dropout(0.1)
        self.vtx_dropout = nn.Dropout(0.1)

        self.Linear = nn.Linear(100, len(self.classes))
        
    def forward(self, inpt):
         
        _, cpf_features, _, vtx_features = inpt[0], inpt[1], inpt[2], inpt[3]
                
        cpf, vtx = self.InputProcess(cpf_features, vtx_features)
        
        cpf = self.cpf_lstm(torch.flip(cpf, dims=[1]))[0][:, -1]
        cpf = self.cpf_dropout(self.cpf_bn(cpf))

        vtx = self.vtx_lstm(torch.flip(vtx, dims=[1]))[0][:, -1]
        vtx = self.vtx_dropout(self.vtx_bn(vtx))

        fts = torch.cat((cpf, vtx), dim=1)
        fts = self.DenseClassifier(fts)

        output = self.Linear(fts)

        return output
        
    def calculate_roc_list(
        self,
        predictions,
        truth,
    ):
        """
        ROC 곡선 계산용 데이터 준비 (HLT 버전)
        
        HLT 모델용 ROC 계산으로, 타우 클래스가 포함된 6-class 버전입니다.
        
        주요 판별기들:
        - bvsl: b vs light (가장 중요한 b-tagging 성능 지표)
        - bvsc: b vs c (heavy flavor 구분)  
        - cvsb: c vs b (c-tagging 성능)
        - cvsl: c vs light (c-tagging vs 배경)
        - bvsall: b vs 모든 다른 클래스 (전체 b-tagging 성능)
        - uds_vs_g: uds vs gluon (light flavor 내부 구분)
        
        Args:
            predictions: 모델 예측 확률 [batch_size, 6]
            truth: 실제 클래스 레이블 [batch_size]
        
        Returns:
            ROC 곡선 그리기에 필요한 모든 정보
        """
        
        # 확률 정규화 (softmax 적용)
        if np.abs(np.mean(np.sum(predictions, axis=-1)) - 1) > 1e-3:
            predictions = softmax(predictions, axis=-1)

        # 클래스 인덱스 추출
        b_index   = list(self.classes).index('b')
        c_index   = list(self.classes).index('c')
        uds_index = list(self.classes).index('uds')
        g_index   = list(self.classes).index('g')
        taup_index = list(self.classes).index('taup')
        taum_index = list(self.classes).index('taum')
        
        # 클래스별 마스크 생성
        b_jets   = (truth == b_index)
        tau_jets = (truth == taup_index) | (truth == taum_index)
        c_jets   = (truth == c_index)
        uds_jets = (truth == uds_index)
        g_jets   = (truth == g_index)
        l_jets   = uds_jets | g_jets  # light jets = uds + gluon
        summed_jets = b_jets + c_jets + l_jets + tau_jets

        # 클래스별 예측 확률 추출
        b_pred = predictions[:, b_index]
        taup_pred = predictions[:, taup_index]
        taum_pred = predictions[:, taum_index]
        c_pred = predictions[:, c_index]
        uds_pred = predictions[:, uds_index]
        g_pred = predictions[:, g_index]
        l_pred = predictions[:, [uds_index, g_index]].sum(axis=1)  # light 확률 합산

        # 판별기 계산 (0으로 나누기 방지)
        bvsl = np.where((b_pred + l_pred) > 0, (b_pred) / (b_pred + l_pred), -1)
        bvsc = np.where((b_pred + c_pred) > 0, (b_pred) / (b_pred + c_pred), -1)
        cvsb = np.where((b_pred + c_pred) > 0, (c_pred) / (b_pred + c_pred), -1)
        cvsl = np.where((l_pred + c_pred) > 0, (c_pred) / (l_pred + c_pred), -1)
        bvsall = np.where(
            (b_pred + l_pred + c_pred + taup_pred + taum_pred) > 0, 
            (b_pred) / (b_pred + l_pred + c_pred + taup_pred + taum_pred), -1
        )
        uds_vs_g = np.where((uds_pred + g_pred) > 0, (uds_pred) / (uds_pred + g_pred), -1)

        # 베토 조건 설정 (타우 제외 처리 포함)
        tau_veto = (truth != taup_index) & (truth != taum_index) & (summed_jets != 0)
        b_veto = (truth != b_index) & tau_veto & (summed_jets != 0)
        c_veto = (truth != c_index) & tau_veto & (summed_jets != 0)
        bc_veto = b_veto & c_veto
        l_veto = (truth != uds_index) & (truth != g_index) & tau_veto & (summed_jets != 0)
        no_veto = np.ones(b_veto.shape, dtype=bool)

        # 결과 정리
        labels = ["bvsl", "bvsc", "cvsb", "cvsl", "bvsall", "uds_vs_g"]
        discs = [bvsl, bvsc, cvsb, cvsl, bvsall, uds_vs_g]
        vetos = [c_veto, l_veto, l_veto, b_veto, no_veto, bc_veto]
        truths = [b_jets, b_jets, c_jets, c_jets, b_jets, uds_jets]
        xlabels = [
            "b-identification", "b-identification", "c-identification",
            "c-identification", "b-identification", "uds-identification",
        ]
        ylabels = ["light mis-id.", "c mis-id", "b mis-id.", "light mis-id.", "mis-id.", "gluons mis-id."]

        return discs, truths, vetos, labels, xlabels, ylabels
        

class MoDJet(DeepJet):

    classes = {
        "b": ["isB"],
        "bb": ["isBB", "isGBB"],
        "leptonicB": ["isLeptonicB", "isLeptonicB_C"],
        "c": ["isC", "isCC", "isGCC"],
        "uds": ["isU", "isD", "isS"],
        "g": ["isG"],
    }

    global_features = [
        "jet_px",
        "jet_py",
        "jet_pz",
        "jet_energy",
        "jet_mass",
        "n_Cpfcand",
        "n_Npfcand",
        "nsv",
        "npv",
        "TagVarCSV_trackSumJetEtRatio",
        "TagVarCSV_trackSumJetDeltaR",
        "TagVarCSV_vertexCategory",
        "TagVarCSV_trackSip2dValAboveCharm",
        "TagVarCSV_trackSip2dSigAboveCharm",
        "TagVarCSV_trackSip3dValAboveCharm",
        "TagVarCSV_trackSip3dSigAboveCharm",
        "TagVarCSV_jetNSelectedTracks",
        "TagVarCSV_jetNTracksEtaRel",
    ]

    cpf_candidates = [
        "Cpfcan_px",
        "Cpfcan_py",
        "Cpfcan_pz",
        "Cpfcan_e",
        "Cpfcan_mass",
        "Cpfcan_BtagPf_trackEtaRel",
        "Cpfcan_BtagPf_trackPtRel",
        "Cpfcan_BtagPf_trackPPar",
        "Cpfcan_BtagPf_trackDeltaR",
        "Cpfcan_BtagPf_trackPParRatio",
        "Cpfcan_BtagPf_trackSip2dVal",
        "Cpfcan_BtagPf_trackSip2dSig",
        "Cpfcan_BtagPf_trackSip3dVal",
        "Cpfcan_BtagPf_trackSip3dSig",
        "Cpfcan_BtagPf_trackJetDistVal",
        "Cpfcan_ptrel",
        "Cpfcan_drminsv",
        "Cpfcan_VTX_ass",
        "Cpfcan_puppiw",
        "Cpfcan_chi2",
        "Cpfcan_quality",
    ]

    npf_candidates = [
        "Npfcan_px",
        "Npfcan_py",
        "Npfcan_pz",
        "Npfcan_e",
        "Npfcan_mass",
        "Npfcan_ptrel",
        "Npfcan_deltaR",
        "Npfcan_isGamma",
        "Npfcan_HadFrac",
        "Npfcan_drminsv",
        "Npfcan_puppiw",
    ]

    vtx_features = [
        "sv_px",
        "sv_py",
        "sv_pz",
        "sv_e",
        "sv_mass",
        "sv_deltaR",
        "sv_ntracks",
        "sv_chi2",
        "sv_normchi2",
        "sv_dxy",
        "sv_dxysig",
        "sv_d3d",
        "sv_d3dsig",
        "sv_costhetasvpv",
        "sv_enratio",
    ]

class DeepJetHLT_custom(DeepJetHLT):
    
    cpf_candidates = [
        "jet_pfcand_deta",
        "jet_pfcand_dphi",
        "jet_pfcand_pt_log",
        "jet_pfcand_energy_log",
        "jet_pfcand_eta",
        "jet_pfcand_charge",
        # "jet_pfcand_frompv",
        # "jet_pfcand_nlostinnerhits",
        "jet_pfcand_track_chi2",
        "jet_pfcand_track_qual",
        "jet_pfcand_dz",
        "jet_pfcand_dzsig",
        "jet_pfcand_dxy",
        "jet_pfcand_dxysig",
        "jet_pfcand_etarel",
        # "jet_pfcand_pperp_ratio",
        # "jet_pfcand_ppara_ratio",
        "jet_pfcand_trackjet_d3d",
        "jet_pfcand_trackjet_d3dsig",
        # "jet_pfcand_trackjet_dist",
        # "jet_pfcand_trackjet_decayL",
        # "jet_pfcand_npixhits",
        # "jet_pfcand_nstriphits",
    ]
    
    vtx_features = [
        "jet_sv_deta",
        "jet_sv_dphi",
        "jet_sv_pt_log",
        "jet_sv_mass",
        "jet_sv_eta",
        # "jet_sv_ntrack",
        # "jet_sv_chi2",
        "jet_sv_dxy",
        "jet_sv_dxysig",
        "jet_sv_d3d",
        "jet_sv_d3dsig"
    ]

class DeepJetHLTwithGlobal(DeepJetHLT):
    """
    DeepJetHLT with Global Features: Global 특성을 포함한 HLT 버전
    
    이 모델은 DeepJetHLT에 Global 특성을 추가한 하이브리드 버전입니다.
    
    주요 특징:
    - DeepJetHLT의 빠른 속도 유지
    - Global 특성 추가로 정확도 향상  
    - CPF + VTX + Global의 3가지 정보 결합
    - 여전히 NPF는 사용하지 않음 (속도 우선)
    
    사용 사례:
    - 정확도와 속도의 균형이 필요한 경우
    - HLT에서 더 나은 성능이 요구되는 특별한 트리거
    - 오프라인 분석에서 빠른 예비 선별용
    """

    # =========================
    # Global 특성 정의 (5개)
    # =========================
    
    # 제트 전체의 고수준 물리 정보
    # 계산 부담을 최소화하면서 중요한 정보만 선별
    global_features = [
        "jet_eta",           # 방향 정보 (검출기 영역)
        "jet_phi",           # 방위각
        "jet_pt_corr",       # 보정된 횡운동량 (가장 중요!)
        "jet_ncand",         # 입자 후보 개수 (제트 복잡도)
        "jet_energy_log",    # 로그 에너지 (넓은 범위 표현)
    ]

    cpf_candidates = [
        "jet_pfcand_deta",
        "jet_pfcand_dphi",
        "jet_pfcand_pt_log",
        "jet_pfcand_energy_log",
        "jet_pfcand_eta",
        "jet_pfcand_charge",
        "jet_pfcand_frompv",
        "jet_pfcand_nlostinnerhits",
        "jet_pfcand_track_chi2",
        "jet_pfcand_track_qual",
        "jet_pfcand_dz",
        "jet_pfcand_dzsig",
        "jet_pfcand_dxy",
        "jet_pfcand_dxysig",
        "jet_pfcand_etarel",
        "jet_pfcand_pperp_ratio",
        "jet_pfcand_ppara_ratio",
        "jet_pfcand_trackjet_d3d",
        "jet_pfcand_trackjet_d3dsig",
        "jet_pfcand_trackjet_dist",
        "jet_pfcand_trackjet_decayL",
        "jet_pfcand_npixhits",
        "jet_pfcand_nstriphits",
    ]

    vtx_features = [
        "jet_sv_deta",
        "jet_sv_dphi",
        "jet_sv_pt_log",
        "jet_sv_mass",
        "jet_sv_eta",
        "jet_sv_ntrack",
        "jet_sv_chi2",
        "jet_sv_dxy",
        "jet_sv_dxysig",
        "jet_sv_d3d",
        "jet_sv_d3dsig"
    ]
    def __init__(self,
                 config,
                 cpf_conv = [64, 32, 32, 8],
                 vtx_conv = [64, 32, 32, 8],
                 n_layers_lstm = 1,
                 lstm_dim = [150, 50],
                 dense_clas_dim = [200, 100, 100, 100, 100, 100, 100, 100, 100],
                 **kwargs
        ):
    
        super().__init__(config, **kwargs)
    
        global_dim, cpf_dim, _, vtx_dim, _ = self.all_model_features_length()  
    
        cpf_conv = [cpf_dim] + cpf_conv
        vtx_conv = [vtx_dim] + vtx_conv
    
        self.InputProcess = InputProcess_HLT(cpf_conv, vtx_conv)
    
        dense_clas_dim_full = [sum(lstm_dim) + global_dim] + dense_clas_dim
        self.DenseClassifier = DenseClassifier(dense_clas_dim_full)
    
        self.global_bn = torch.nn.BatchNorm1d(global_dim, eps=0.001, momentum=0.6)
        self.cpf_lstm = torch.nn.LSTM(
            input_size=cpf_conv[-1], hidden_size=lstm_dim[0], num_layers=n_layers_lstm, batch_first=True
        )
        self.vtx_lstm = torch.nn.LSTM(
            input_size=vtx_conv[-1], hidden_size=lstm_dim[1],  num_layers=n_layers_lstm, batch_first=True
        )
    
        self.cpf_bn = torch.nn.BatchNorm1d(lstm_dim[0], eps=0.001, momentum=0.6)
        self.vtx_bn = torch.nn.BatchNorm1d(lstm_dim[1], eps=0.001, momentum=0.6)
    
        self.cpf_dropout = nn.Dropout(0.1)
        self.vtx_dropout = nn.Dropout(0.1)
    
        self.Linear = nn.Linear(100, len(self.classes))
    
    def forward(self, inpt):
    
        global_features, cpf_features, _, vtx_features = inpt[0], inpt[1], inpt[2], inpt[3]
    
        global_features = self.global_bn(global_features)
    
        cpf, vtx = self.InputProcess(cpf_features, vtx_features)
    
        cpf = self.cpf_lstm(torch.flip(cpf, dims=[1]))[0][:, -1]
        cpf = self.cpf_dropout(self.cpf_bn(cpf))
    
        vtx = self.vtx_lstm(torch.flip(vtx, dims=[1]))[0][:, -1]
        vtx = self.vtx_dropout(self.vtx_bn(vtx))
    
        fts = torch.cat((global_features, cpf, vtx), dim=1)
        fts = self.DenseClassifier(fts)
    
        output = self.Linear(fts)
    
        return output
