# NanoAOD 호환 Processor
# 가변 길이 배열(제트 개수가 다른 이벤트) 처리를 위한 커스텀 processor

import awkward as ak
import numpy as np
from functools import reduce
from utils.coffea_processors.base import DataPreprocessing_BaseClass
from utils.dataset.structured_arrays import (
    structured_array_from_tree,
    structured_array_from_tree_truth_from_dict,
    structured_custom_array_from_tree,
)


class NanoAODProcessor(DataPreprocessing_BaseClass):
    """
    NanoAOD 형식의 가변 길이 제트 배열을 처리하는 processor
    """
    
    def callColumnAccumulator(self, output, events, flag, **kwargs):
        # NanoAOD는 가변 길이이므로 flatten을 먼저 수행
        print(f"Processing {len(events)} events...")
        
        # 제트 데이터를 먼저 flatten하여 제트별 레코드로 변환
        jet_pt = ak.flatten(events[self.pt_key], axis=None)
        jet_eta = ak.flatten(events[self.eta_key], axis=None)
        
        # pt, eta 조건으로 제트 선별
        pt_slice = np.logical_and(
            ak.to_numpy(jet_pt) >= min(self.bins_pt),
            ak.to_numpy(jet_pt) < max(self.bins_pt),
        )
        eta_slice = np.logical_and(
            ak.to_numpy(jet_eta) >= min(self.bins_eta),
            ak.to_numpy(jet_eta) < max(self.bins_eta),
        )
        
        # 조건을 만족하는 제트만 선택
        jet_mask = pt_slice & eta_slice
        
        print(f"Found {np.sum(jet_mask)} jets passing pt/eta cuts out of {len(jet_pt)} total jets")
        
        if np.sum(jet_mask) == 0:
            print("Warning: No jets pass the selection criteria!")
            # 빈 배열 반환
            return self._return_empty_arrays()
            
        # 이벤트 인덱스 생성 (어떤 제트가 어느 이벤트에서 왔는지)
        event_indices = ak.flatten(
            ak.broadcast_arrays(
                ak.local_index(events[self.pt_key], axis=1),
                events[self.pt_key]
            )[0],
            axis=None
        )
        
        # 선택된 제트들의 이벤트 인덱스
        selected_event_indices = ak.to_numpy(event_indices)[jet_mask]
        
        # Truth 라벨 처리 (NanoAOD 호환)
        truth_arr_flat = {}
        
        if isinstance(self.truths, dict):
            # Dictionary 형태의 truth (config에서 정의된 조건들)
            print(f"Processing truth labels: {list(self.truths.keys())}")
            
            for truth_key, conditions in self.truths.items():
                # 각 truth 라벨에 대한 조건들을 평가
                truth_mask = np.ones(len(ak.flatten(events[self.pt_key], axis=None)), dtype=bool)
                
                # 조건이 리스트 형태인 경우
                if isinstance(conditions, list):
                    for condition_dict in conditions:
                        for branch_name, condition_values in condition_dict.items():
                            # 해당 브랜치 데이터 가져오기
                            if branch_name in events.fields:
                                branch_data = ak.to_numpy(ak.flatten(events[branch_name], axis=None))
                                
                                # 조건 평가
                                if isinstance(condition_values, list):
                                    # 값 리스트인 경우 (예: [5] → hadronFlavour == 5)
                                    branch_mask = np.isin(branch_data, condition_values)
                                elif isinstance(condition_values, dict):
                                    # 연산자가 포함된 경우 (예: {">": -1})
                                    for operator, value in condition_values.items():
                                        if operator == ">":
                                            branch_mask = branch_data > value
                                        elif operator == "<":
                                            branch_mask = branch_data < value
                                        elif operator == ">=":
                                            branch_mask = branch_data >= value
                                        elif operator == "<=":
                                            branch_mask = branch_data <= value
                                        elif operator == "==":
                                            branch_mask = branch_data == value
                                        else:
                                            branch_mask = np.ones_like(branch_data, dtype=bool)
                                else:
                                    # 단일 값인 경우
                                    branch_mask = branch_data == condition_values
                                    
                                truth_mask = truth_mask & branch_mask
                            else:
                                print(f"Warning: Branch {branch_name} not found in events")
                                truth_mask = np.zeros_like(truth_mask, dtype=bool)
                
                # 제트 마스크 적용
                truth_arr_flat[truth_key] = truth_mask[jet_mask]
                print(f"Truth {truth_key}: {np.sum(truth_arr_flat[truth_key])} jets selected")
        
        else:
            # 간단한 truth 처리 (브랜치 이름 리스트)
            print(f"Processing simple truth branches: {self.truths}")
            for truth_key in self.truths:
                if truth_key in events.fields:
                    truth_values = ak.to_numpy(ak.flatten(events[truth_key], axis=None))
                    truth_arr_flat[truth_key] = truth_values[jet_mask]
                else:
                    print(f"Warning: Truth branch {truth_key} not found")
                    truth_arr_flat[truth_key] = np.zeros(np.sum(jet_mask), dtype=bool)
        
        # Truth 조건 확인
        truth_condition = reduce(
            np.logical_or,
            [
                truth_arr_flat[truth]
                for truth in (
                    self.truths.keys()
                    if isinstance(self.truths, dict)
                    else self.truths
                )
            ],
        )
        
        # 최종 데이터 슬라이스  
        final_mask = truth_condition
        print(f"Final selection: {np.sum(final_mask)} jets after truth cuts")
        
        if np.sum(final_mask) == 0:
            print("Warning: No jets pass truth selection!")
            return self._return_empty_arrays()
        
        # 최종 선택된 제트들의 이벤트 인덱스
        final_event_indices = selected_event_indices[final_mask]
        n_final_jets = len(final_event_indices)
        
        # Global features 처리 (제트별로 해당 이벤트의 값 할당)
        global_arr = np.zeros(
            n_final_jets,
            dtype=[(feat, self.precision) for feat in self.global_features]
        )
        
        for feat in self.global_features:
            if feat in events.fields:
                # 각 제트에 대해 해당 이벤트의 feature 값 할당
                feature_values = []
                for evt_idx in final_event_indices:
                    # 해당 이벤트의 feature 값 (스칼라)
                    evt_value = events[feat][evt_idx]
                    # awkward scalar를 numpy로 변환
                    if hasattr(evt_value, 'to_numpy'):
                        evt_value = evt_value.to_numpy()
                    elif hasattr(evt_value, '__array__'):
                        evt_value = np.array(evt_value)
                    else:
                        evt_value = float(evt_value)
                    feature_values.append(evt_value)
                
                global_arr[feat] = np.array(feature_values, dtype=self.precision)
            else:
                print(f"Warning: Global feature {feat} not found in events")
                global_arr[feat] = np.zeros(n_final_jets, dtype=self.precision)
        
        # CPF, NPF, VTX arrays (NanoAOD에서는 보통 비어있음)
        cpf_arr = np.array([])  # 빈 배열
        npf_arr = np.array([])  # 빈 배열  
        vtx_arr = np.array([])  # 빈 배열
        lt_arr = np.array([])   # 빈 배열
        
        # Truth 배열 (최종 선택된 제트들만)
        truth_final = {}
        for truth_key in (self.truths.keys() if isinstance(self.truths, dict) else self.truths):
            truth_final[truth_key] = truth_arr_flat[truth_key][final_mask]
        
        # Process 배열 (모든 제트에 동일한 process flag)
        process = np.full(n_final_jets, flag, dtype=np.int32)
        
        print(f"Returning arrays with {n_final_jets} jets")
        
        return (
            global_arr,
            cpf_arr, 
            npf_arr,
            vtx_arr,
            lt_arr,
            truth_final,
            process,
        )
    
    def _return_empty_arrays(self):
        """빈 배열들을 반환하는 헬퍼 함수"""
        empty_global = np.array([], dtype=[(feat, self.precision) for feat in self.global_features])
        empty_truth = {}
        for truth_key in (self.truths.keys() if isinstance(self.truths, dict) else self.truths):
            empty_truth[truth_key] = np.array([], dtype=np.bool8)
        
        return (
            empty_global,   # global_arr
            np.array([]),   # cpf_arr
            np.array([]),   # npf_arr  
            np.array([]),   # vtx_arr
            np.array([]),   # lt_arr
            empty_truth,    # truth
            np.array([]),   # process
        )
