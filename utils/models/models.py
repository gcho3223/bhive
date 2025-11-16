"""
B-tagging 모델 팩토리 (Model Factory)

이 파일은 사용 가능한 모든 b-tagging 모델들을 관리하는 중앙 집중식 시스템입니다.
새로운 모델을 추가하거나 기존 모델을 사용할 때 이 파일을 통해 관리됩니다.

작동 원리:
1. ModelName 클래스: 사용 가능한 모델들의 이름을 상수로 정의
2. BTaggingModels 함수: 모델 이름을 받아서 실제 모델 객체를 생성하여 반환

장점:
- 중앙 집중식 관리: 모든 모델을 한 곳에서 관리
- 타입 안정성: 오타나 잘못된 모델명 방지  
- 확장성: 새 모델 추가가 쉬움
"""

class ModelName:
    """
    사용 가능한 모든 b-tagging 모델들의 이름 상수
    
    이 클래스는 네임스페이스 역할을 하며, 각 모델의 문자열 이름을 상수로 저장합니다.
    오타를 방지하고 IDE의 자동완성 기능을 활용할 수 있습니다.
    """
    
    # =========================
    # DeepJet 계열 모델들
    # =========================
    
    DeepJet = "DeepJet"                              # 원본 DeepJet: 전체 입자 정보 사용
    DeepJetHLT = "DeepJetHLT"                        # HLT용 DeepJet: 빠른 실시간 처리
    DeepJetHLT_custom = "DeepJetHLT_custom"          # 커스텀 HLT: 일부 특성 제거된 버전
    DeepJetHLTwithGlobal = "DeepJetHLTwithGlobal"    # Global 특성 포함한 HLT 버전
    
    # =========================
    # 간단한 분류기
    # =========================
    
    SimpleHLTClassifier = "SimpleHLTClassifier"       # 가장 단순한 완전연결 신경망
    
    # =========================
    # Transformer 기반 모델들
    # =========================
    # Attention 메커니즘을 사용하는 최신 아키텍처들
    
    ParticleTransformer = "ParticleTransformer"       # 기본 ParticleTransformer
    ParticleTransformer2 = "ParticleTransformer2"     # 개선된 버전 2
    ParticleTransformer2_LT = "ParticleTransformer2_LT"  # Light 버전 (경량화)
    
    # 타우 레톤 특화 버전들
    ParticleTransformer2_LT_tau = "ParticleTransformer2_LT_tau"
    ParticleTransformer2_LT_tau_all = "ParticleTransformer2_LT_tau_all"  
    ParticleTransformer2_LT_tau_Big = "ParticleTransformer2_LT_tau_Big"     # 큰 모델
    ParticleTransformer2_LT_tau_Huge = "ParticleTransformer2_LT_tau_Huge"   # 매우 큰 모델
    
    # HLT용 Transformer들
    ParticleTransformerHLT = "ParticleTransformerHLT"
    GlobalParticleTransformerHLT = "GlobalParticleTransformerHLT"
    
    # =========================
    # 특수 목적 모델들
    # =========================
    
    UParT_v0 = "UParT_v0"                            # Universal ParT
    FP16ParticleTransformer = "FP16ParticleTransformer"  # 16비트 정밀도 버전 (메모리 절약)
    MoDJet = "MoDJet"                                # Moment-based DeepJet
    
    # =========================
    # DeepJet + Transformer 하이브리드
    # =========================
    
    DeepJetTransformer = "DeepJetTransformer"        # DeepJet + Transformer 결합
    DeepJetTransformerHLT = "DeepJetTransformerHLT"  # HLT용 하이브리드
    UDeepJetTransformerHLT = "UDeepJetTransformerHLT"  # Universal 버전
    GlobalDeepJetTransformerHLT = "GlobalDeepJetTransformerHLT"  # Global 특성 포함
    
    # =========================
    # ParticleNet 계열
    # =========================
    # 그래프 신경망 기반 모델들
    
    ParticleNet = "ParticleNet"                      # 기본 ParticleNet
    ParticleNet_InPro = "ParticleNet_InPro"          # Input Processing 개선 버전
    ParticleNet_InProHLT = "ParticleNet_InProHLT"    # HLT용 버전
    UParticleNet_InProHLT = "UParticleNet_InProHLT"  # Universal HLT 버전
    ParticleNetHION = "ParticleNetHION"              # Heavy Ion 충돌용
    
    # =========================
    # L1 트리거용 모델들 (실시간 처리)
    # =========================
    
    L1TKerasDeepSet = "L1TKerasDeepSet"              # Keras 기반 DeepSet
    L1TTorchBase = "L1TTorchBase"                    # PyTorch 기반 L1T
    
    # =========================
    # 실험적/특수 모델들
    # =========================
    
    LZ4PAIReDTagger = "LZ4PAIReDTagger"              # 압축 알고리즘 기반
    DeepJet_PAIReD = "DeepJet_PAIReD"                # PAIReD 결합 버전
    
    # 주석 처리된 모델들 (개발 중 또는 사용 중단)
    #PAIReDTagger = "PAIReDTagger" 
    #ParT_cls = "ParT_cls"

    
def BTaggingModels(model: str = "", *args, **kwargs):
    """
    모델 팩토리 함수: 모델 이름으로부터 실제 모델 객체를 생성
    
    이 함수는 팩토리 패턴을 구현합니다. 문자열로 된 모델 이름을 받아서
    해당하는 모델 클래스를 동적으로 import하고 인스턴스를 생성하여 반환합니다.
    
    장점:
    - 지연 로딩(Lazy Loading): 필요한 모델만 import
    - 메모리 효율: 사용하지 않는 모델은 메모리에 로드되지 않음
    - 모듈화: 각 모델이 독립적인 파일에 저장됨
    
    Args:
        model (str): 생성할 모델의 이름 (ModelName 클래스의 상수 사용 권장)
        *args: 모델 생성자에 전달할 위치 인자들
        **kwargs: 모델 생성자에 전달할 키워드 인자들
        
    Returns:
        생성된 모델 객체 (Classifier_base를 상속받은 클래스의 인스턴스)
        
    Raises:
        NotImplementedError: 지원하지 않는 모델 이름을 전달했을 때
        
    Example:
        >>> model = BTaggingModels(ModelName.DeepJetHLT, config=my_config)
        >>> predictions = model.predict(input_data)
    """
    
    # match-case 구문: Python 3.10+의 패턴 매칭 (switch-case와 유사)
    match model:
        
        # =========================
        # DeepJet 계열 모델들
        # =========================
        
        case ModelName.DeepJet:
            # 동적 import: 이 모델이 실제로 사용될 때만 모듈을 불러옴
            from utils.models.deepjet import DeepJet
            return DeepJet(*args, **kwargs)
            
        case ModelName.DeepJetHLT:
            # HLT용 DeepJet: 실시간 처리에 최적화된 버전
            from utils.models.deepjet import DeepJetHLT
            return DeepJetHLT(*args, **kwargs)
            
        case ModelName.DeepJetHLT_custom:
            # 커스텀 HLT: 일부 특성을 제거하여 경량화한 버전
            from utils.models.deepjet import DeepJetHLT_custom
            return DeepJetHLT_custom(*args, **kwargs)
            
        case ModelName.DeepJetHLTwithGlobal:
            # Global 특성을 포함한 HLT 버전 (더 많은 정보 사용)
            from utils.models.deepjet import DeepJetHLTwithGlobal
            return DeepJetHLTwithGlobal(*args, **kwargs)
            
        # =========================
        # 간단한 분류기
        # =========================
        
        case ModelName.SimpleHLTClassifier:
            # 가장 단순한 완전연결 신경망 (학습용 또는 베이스라인)
            from utils.models.simple_hlt_classifier import SimpleHLTClassifier
            return SimpleHLTClassifier(*args, **kwargs)
        # =========================
        # 실험적/특수 모델들
        # =========================
        
        case ModelName.UParT_v0:
            # Universal ParticleTransformer: 범용 목적의 transformer
            from utils.models.UParT_v0 import UParT_v0
            return UParT_v0(*args, **kwargs)
            
        case ModelName.MoDJet:
            # Moment-based DeepJet: 모멘트 기반 특성을 사용하는 버전
            from utils.models.deepjet import MoDJet 
            return MoDJet(*args, **kwargs)
            
        # =========================
        # ParticleTransformer 계열
        # =========================
        
        case ModelName.ParticleTransformer:
            # 기본 ParticleTransformer: Attention 메커니즘 사용
            from utils.models.particletransformer import ParticleTransformer
            return ParticleTransformer(*args, **kwargs)
            
        case ModelName.ParticleTransformer2:
            # 개선된 ParticleTransformer 버전 2
            from utils.models.particletransformer2 import ParticleTransformer2
            return ParticleTransformer2(*args, **kwargs)
            
        case ModelName.ParticleTransformer2_LT:
            # Light 버전: 경량화된 ParticleTransformer2
            from utils.models.particletransformer2_LT import ParticleTransformer2
            return ParticleTransformer2(*args, **kwargs)
            
        # =========================
        # 타우 특화 Transformer들
        # =========================
        
        case ModelName.ParticleTransformer2_LT_tau:
            # 타우 레톤 식별에 특화된 버전
            from utils.models.particletransformer2_LT import ParticleTransformer2_tau
            return ParticleTransformer2_tau(*args, **kwargs)
            
        case ModelName.ParticleTransformer2_LT_tau_all:
            # 모든 타우 유형을 다루는 버전
            from utils.models.particletransformer2_LT import ParticleTransformer2_tau_all
            return ParticleTransformer2_tau_all(*args, **kwargs)
            
        case ModelName.ParticleTransformer2_LT_tau_Big:
            # 큰 타우 모델: 6개 인코더, 192차원 임베딩
            from utils.models.particletransformer2_LT import ParticleTransformer2_tau
            return ParticleTransformer2_tau(*args, num_enc=6, embed_dim=192, **kwargs)
            
        case ModelName.ParticleTransformer2_LT_tau_Huge:
            # 매우 큰 타우 모델: 12개 인코더, 192차원 임베딩
            from utils.models.particletransformer2_LT import ParticleTransformer2_tau
            return ParticleTransformer2_tau(*args, num_enc=12, embed_dim=192, **kwargs)
        case ModelName.ParticleTransformerHLT:
            from utils.models.particletransformer import ParticleTransformerHLT
            return ParticleTransformerHLT(*args, **kwargs)
        case ModelName.GlobalParticleTransformerHLT:
            from utils.models.particletransformer import GlobalParticleTransformerHLT
            return GlobalParticleTransformerHLT(*args, **kwargs)
        case ModelName.FP16ParticleTransformer:
            from utils.models.fp16particletransformer import FP16ParticleTransformer
            return FP16ParticleTransformer(*args, **kwargs)
        case ModelName.DeepJetTransformer:
            from utils.models.deepjettransformer import DeepJetTransformer
            return DeepJetTransformer(*args, **kwargs)
        case ModelName.DeepJetTransformerHLT:
            from utils.models.deepjettransformer import  DeepJetTransformerHLT
            return DeepJetTransformerHLT(*args, **kwargs)
        case ModelName.UDeepJetTransformerHLT:
            from utils.models.deepjettransformer import  UDeepJetTransformerHLT
            return UDeepJetTransformerHLT(*args, **kwargs)
        case ModelName.GlobalDeepJetTransformerHLT:
            from utils.models.deepjettransformer import  GlobalDeepJetTransformerHLT
            return GlobalDeepJetTransformerHLT(*args, **kwargs)
        case ModelName.ParticleNet_InPro:
            from utils.models.particlenet_InPro import ParticleNetTagger as ParticleNet_InPro
            return ParticleNet_InPro(*args, **kwargs)
        case ModelName.ParticleNet:
            from utils.models.particlenet_base import ParticleNetTagger
            return ParticleNetTagger(*args, **kwargs)
        case ModelName.ParticleNet_InProHLT:
            from utils.models.particlenet_InPro import ParticleNetTaggerHLT as ParticleNet_InProHLT
            return ParticleNet_InProHLT(*args, **kwargs)
        case ModelName.UParticleNet_InProHLT:
            from utils.models.particlenet_InPro import UParticleNetTaggerHLT as UParticleNet_InProHLT
            return UParticleNet_InProHLT(*args, **kwargs)
        case ModelName.L1TKerasDeepSet:
            from utils.models.l1t_kerasDeepset import L1TKerasDeepSet
            return L1TKerasDeepSet(*args, **kwargs)
        case ModelName.L1TTorchBase:
            from utils.models.l1t_base import L1TTorchBase
            return L1TTorchBase(*args, **kwargs)
        case ModelName.LZ4PAIReDTagger:
            from utils.models.LZ4PAIReDTagger import LZ4PAIReDTagger
            return LZ4PAIReDTagger(*args, **kwargs)
        case ModelName.DeepJet_PAIReD:
            # PAIReD 압축 기술과 결합된 DeepJet
            from utils.models.deepjet import DeepJet_PAIReD   
            return DeepJet_PAIReD(*args, **kwargs)
            
        # =========================
        # 기본 case: 지원하지 않는 모델
        # =========================
        
        case _:
            # 와일드카드(_): 위의 모든 case에 해당하지 않는 경우
            # 명확한 에러 메시지와 함께 예외 발생
            available_models = [
                name for name in dir(ModelName) 
                if not name.startswith('_')  # private 속성 제외
            ]
            raise NotImplementedError(
                f"모델 '{model}'은 구현되지 않았습니다.\n"
                f"사용 가능한 모델들: {', '.join(available_models[:10])}..."  # 처음 10개만 표시
                f"\n전체 목록은 ModelName 클래스를 참조하세요."
            )

# =========================            
# 개발 중이거나 사용 중단된 모델들
# =========================

"""
아래는 현재 주석 처리된 모델들입니다.
개발 중이거나 사용이 중단되었거나 특별한 이유로 비활성화되었습니다.

활성화하려면:
1. 아래 주석을 해제
2. ModelName 클래스에서도 해당 상수들의 주석 해제
3. 필요한 의존성과 모듈이 있는지 확인

case ModelName.PAIReDTagger:
    # PAIReD 압축 기술 기반 태거 (원본 버전)
    from utils.models.PAIReDTagger import PAIReDTagger
    return PAIReDTagger(*args, **kwargs)
    
case ModelName.ParT_cls:
    # Paired ParticleTransformer 분류기
    from utils.models.ParT_Paired import ParT_cls   
    return ParT_cls(**kwargs)       
""" 