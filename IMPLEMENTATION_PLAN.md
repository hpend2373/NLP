# Paracrine Ossification Circuit 분석 구현 계획

## 현재 상태
- ✅ Gene marker 시각화 스크립트 (하드코딩됨)
- ❌ 실제 scRNA-seq 분석 파이프라인 없음
- ❌ 원본 데이터 (GSE126060, GSE188758, GSE241505) 없음

## 목표
"분업화된 파라크린 골화 회로" 스토리를 데이터로 검증

---

## Phase 1: 데이터 로딩 및 전처리 (1주)

### Task 1.1: GEO 데이터 다운로드
```bash
# 마우스 HO 데이터
# GSE126060: burn/tenotomy HO (Day0/3/7/21)
# GSE188758: Achilles tendon puncture (ATP) model

# 인간 OPLL 데이터
# GSE241505: Primary culture-based (G2M removed in QC)
```

**필요 도구:**
- GEOparse
- scanpy.read_*
- anndata

**출력:**
- `data/mouse_ho_integrated.h5ad`
- `data/human_opll.h5ad`

### Task 1.2: 기본 QC 및 클러스터링
```python
import scanpy as sc

# 기본 파이프라인
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata)
sc.pp.scale(adata)
sc.tl.pca(adata)
sc.pp.neighbors(adata)
sc.tl.umap(adata)
sc.tl.leiden(adata)
```

**출력:**
- UMAP with clusters
- Marker genes per cluster
- `results/01_qc/`

### Task 1.3: 세포주기 회귀 (CC-regression)
```python
sc.tl.score_genes_cell_cycle(adata, s_genes=s_genes, g2m_genes=g2m_genes)
sc.pp.regress_out(adata, ['S_score', 'G2M_score'])
```

**검증:**
- UPR score 패턴이 CC-regression 전후 유지되는지 확인
- Unknown 클러스터의 mitotic genes 유지 확인

---

## Phase 2: Commander-Worker 정의 (3일)

### Task 2.1: 후보 클러스터 선정

**마우스 (기존 제안 기반):**
- **Commander 후보**: blastUpclastDown1
  - 특징: TNF/IL-17/angiogenesis/cytokine ↑
- **Worker 후보**: Unknown (SAPs)
  - 특징: mitosis/spindle/cytokinesis + UPR ↑

**인간 (GSE241505):**
- **Commander 후보**: Cluster 3 (IFN/innate high)
- **Worker 후보**: Cluster 4 (osteogenic markers)

### Task 2.2: Commander/Worker 스코어 정의
```python
# Commander score
commander_genes = ['CXCL12', 'BMP2', 'BMP4', 'TGFB1', 'IL6', 'TNF']
sc.tl.score_genes(adata, commander_genes, score_name='commander_score')

# Worker score
worker_genes = ['SP7', 'SPP1', 'RUNX2', 'COL1A1', 'ALPL']
sc.tl.score_genes(adata, worker_genes, score_name='worker_score')

# Osteogenic score
osteogenic_genes = ['SP7', 'SPP1', 'BGLAP', 'IBSP', 'COL1A1']
sc.tl.score_genes(adata, osteogenic_genes, score_name='osteogenic_score')
```

### Task 2.3: UPR 스코어 (기존 Unknown 검증용)
```python
# 마우스 UPR
upr_genes_mouse = ['Hspa5', 'Ddit3', 'Atf4', 'Xbp1', 'Atf6', 'Ern1', 'Eif2ak3']

# 인간 UPR
upr_genes_human = ['HSPA5', 'DDIT3', 'ATF4', 'XBP1', 'ATF6', 'ERN1', 'EIF2AK3']

sc.tl.score_genes(adata, upr_genes_mouse, score_name='upr_score')
```

**출력:**
- `results/02_scores/commander_worker_scores.csv`
- UMAP colored by scores

---

## Phase 3: Ligand-Receptor 분석 (5일)

### Task 3.1: CellChat/LIANA 네트워크
```python
import cellchat as cc
import liana as li

# CellChat
cellchat = cc.CellChat(adata)
cellchat.compute_communication_prob()
cellchat.filter_communication()

# LIANA
li.mt.cellchat(adata)
li.mt.natmi(adata)
```

**핵심 출력:**
- **Sender → Receiver 네트워크** (Chord diagram)
- **Top L-R pairs** (CXCL12-ACKR3, COL6A-SDC4, SPP1-CD44)
- **Day별 비교** (Day3 vs Day7 vs Day21)
- **환자 vs 정상 비교** (질병 특이적 커뮤니케이션)

### Task 3.2: 우선순위 축 확정

**1순위: CXCL12-ACKR3 (동원 축)**
- Sender: blastUpclastUp (염증/반응성)
- Receiver: blastDown1 (초기 전구)
- Downstream: migration/motility module

**2순위: COL6A-SDC4/CD44 (ECM-부착 축)**
- Sender: clastUp1/2 (ECM producer)
- Receiver: clastUp2 (후기 receiver)
- Downstream: adhesion/FAK-PI3K/focal adhesion

**3순위: SPP1-CD44 (골화 연결 축)**
- Sender: 골화 전 단계
- Receiver: Worker (osteogenic)
- Downstream: osteogenic program

### Task 3.3: 3종 세트 시각화
각 L-R 축마다:
1. Ligand 발현 UMAP/Dotplot
2. Receptor 발현 UMAP/Dotplot
3. Downstream module score UMAP/Violin

**출력:**
- `results/03_ligand_receptor/cxcl12_ackr3_axis.png`
- `results/03_ligand_receptor/col6a_sdc_axis.png`
- `results/03_ligand_receptor/spp1_cd44_axis.png`

---

## Phase 4: NicheNet 검증 (3일)

### Task 4.1: Ligand activity 분석
```R
# NicheNet (R 기반)
library(nichenetr)

# Sender ligands
sender_ligands <- expressed_ligands(sender_cells)

# Receiver DE genes
receiver_genes <- deg_analysis(receiver_cells, condition)

# Ligand activity
ligand_activities <- predict_ligand_activities(
  geneset = receiver_genes,
  expressed_ligands = sender_ligands,
  ligand_target_matrix = ligand_target_matrix
)
```

**핵심 질문:**
- Commander 리간드가 Worker의 골화 프로그램을 설명하는가?
- CXCL12/BMP2/TGFB1이 상위 ligand activity를 보이는가?

**출력:**
- Ligand activity ranking barplot
- Predicted target genes heatmap
- Ligand-target network (Cytoscape용)

### Task 4.2: Coupling score 정량화
```python
# Pseudobulk (donor-level aggregation)
coupling_score = (
    commander_ligand_expr.mean() *
    worker_receptor_expr.mean() *
    worker_osteogenic_score.mean()
)

# 환자 vs 정상 비교
coupling_patient = coupling_score[patient_samples].mean()
coupling_normal = coupling_score[normal_samples].mean()
```

**출력:**
- `results/04_nichenet/coupling_score_comparison.csv`
- Scatter: coupling_score vs osteogenic_score
- Boxplot: Patient vs Normal

---

## Phase 5: 검증 체크리스트 (3일)

### ✅ 체크 1: 인간 UPR gene-level 확인
```python
import seaborn as sns

# UPR core genes 비교
upr_genes = ['HSPA5', 'DDIT3', 'ATF4', 'XBP1', 'ATF6', 'ERN1', 'EIF2AK3']

# 마우스 vs 인간 발현 분산
variance_mouse = adata_mouse[:, upr_genes].X.var(axis=0)
variance_human = adata_human[:, upr_genes].X.var(axis=0)

sns.barplot(x=upr_genes, y=[variance_mouse, variance_human])
```

**결론 문장 (예상):**
> "UPR core genes의 발현 분산이 인간 데이터에서 유의하게 낮아(p < 0.01), 이는 배양 기반 데이터의 구조적 특성으로 설명된다."

### ✅ 체크 2: GSE241505 G2M 제거 효과
```python
# Mitotic genes
mitotic_genes = ['MKI67', 'TOP2A', 'CDK1', 'CCNB1', 'STMN1', 'CKS2']

# 마우스 vs 인간 cell fraction
fraction_mouse = (adata_mouse[:, mitotic_genes].X > 0).mean(axis=1)
fraction_human = (adata_human[:, mitotic_genes].X > 0).mean(axis=1)

# 통계 검정
from scipy.stats import mannwhitneyu
stat, pval = mannwhitneyu(fraction_mouse, fraction_human)
```

**결론 문장 (예상):**
> "GSE241505는 QC 단계에서 G2M cycling 세포를 제거하여, 마우스에서 관찰된 mitotic-associated state가 구조적으로 결손되었다(cell fraction: 마우스 15.3% vs 인간 2.1%, p < 0.001)."

### ✅ 체크 3: Commander → Worker 예측 검증
```python
# NicheNet target genes vs actual Worker DE genes
predicted_targets = nichenet_results['target_genes']
actual_deg = sc.tl.rank_genes_groups(adata_worker, groupby='condition')

overlap = set(predicted_targets) & set(actual_deg['names'])
jaccard = len(overlap) / len(set(predicted_targets) | set(actual_deg['names']))
```

**결론 문장 (예상):**
> "Commander 리간드(CXCL12, BMP2, TGFB1)가 예측한 타깃 유전자는 Worker의 실제 골화 프로그램과 유의한 중복을 보였다(Jaccard index = 0.43, p < 0.001)."

---

## Phase 6: 논문 Figure 제작 (5일)

### Figure 5: Paracrine Ossification Circuit (Main)

**Panel A: 개념 다이어그램**
- Commander (신호 조직화) → Worker (골화 실행)
- CXCL12-ACKR3 (동원) → COL6A-SDC (발판) → SPP1-CD44 (골화)

**Panel B: 네트워크 비교**
- Day3 vs Day7 vs Day21 CellChat network
- Commander-Worker edge 강도 변화

**Panel C: 3종 세트 (CXCL12-ACKR3)**
- Ligand UMAP
- Receptor UMAP
- Migration module score

**Panel D: NicheNet 검증**
- Ligand activity ranking
- Predicted vs actual target genes heatmap

**Panel E: Coupling score**
- Scatter: coupling vs osteogenic
- Boxplot: Patient vs Normal (인간 데이터)

**Panel F: 인간 OPLL 검증**
- GSE241505 Commander-Worker 재현
- IFN/innate module (Commander) vs SP7/SPP1 (Worker)

---

## 출력 파일 구조

```
results/
├── 01_qc/
│   ├── umap_clusters.png
│   ├── marker_genes_dotplot.png
│   └── cc_regression_comparison.png
├── 02_scores/
│   ├── commander_worker_scores.csv
│   ├── umap_commander_score.png
│   └── umap_worker_score.png
├── 03_ligand_receptor/
│   ├── cellchat_network_day7.png
│   ├── liana_top_pairs.csv
│   ├── cxcl12_ackr3_axis.png
│   ├── col6a_sdc_axis.png
│   └── spp1_cd44_axis.png
├── 04_nichenet/
│   ├── ligand_activity_ranking.png
│   ├── predicted_target_heatmap.png
│   ├── coupling_score_comparison.csv
│   └── coupling_vs_osteogenic.png
├── 05_validation/
│   ├── upr_variance_comparison.png
│   ├── mitotic_fraction_comparison.png
│   └── target_overlap_jaccard.csv
└── 06_figures/
    └── figure5_paracrine_circuit.pdf
```

---

## 예상 타임라인

| Phase | 기간 | 누적 |
|-------|------|------|
| Phase 1: 데이터 로딩 | 1주 | 1주 |
| Phase 2: Commander-Worker 정의 | 3일 | 10일 |
| Phase 3: L-R 분석 | 5일 | 15일 |
| Phase 4: NicheNet 검증 | 3일 | 18일 |
| Phase 5: 검증 체크리스트 | 3일 | 21일 |
| Phase 6: Figure 제작 | 5일 | 26일 |

**총 소요 시간: 약 4주**

---

## 필요 리소스

### 소프트웨어
```bash
# Python 패키지
pip install scanpy>=1.9.0
pip install cellchat-python
pip install liana
pip install decoupler
pip install GEOparse
pip install anndata
pip install matplotlib seaborn

# R 패키지 (NicheNet)
R -e "install.packages('nichenetr')"
R -e "install.packages('Seurat')"
```

### 하드웨어
- RAM: 최소 32GB (통합 데이터셋 크기에 따라)
- CPU: 8+ cores (병렬 처리용)
- GPU: 불필요 (단순 통계 분석)

### 데이터
- GSE126060: ~5GB
- GSE188758: ~3GB
- GSE241505: ~2GB
- 총 ~10GB disk space

---

## 위험 요소 및 완화 전략

### 위험 1: 데이터 포맷 불일치
- **완화**: GEOparse + scanpy로 자동 변환
- **대안**: 논문 저자에게 h5ad 직접 요청

### 위험 2: Commander-Worker 경계 모호
- **완화**: 점수 기반 정의 (상위 25% 등)
- **대안**: Leiden clustering에 강하게 의존

### 위험 3: NicheNet 계산 시간 초과
- **완화**: 클러스터별 서브샘플링
- **대안**: LIANA의 빠른 method 사용 (cellchat, natmi)

### 위험 4: 인간-마우스 ortholog 매핑
- **완화**: biomaRt 자동 변환
- **검증**: 수동으로 핵심 유전자 확인

---

## 성공 지표

### 최소 성공 기준 (논문 제출 가능)
- ✅ Commander-Worker 클러스터 재현 가능
- ✅ CXCL12-ACKR3 또는 COL6A-SDC 축 중 하나 검증
- ✅ 환자 vs 정상 coupling score 유의차

### 이상적 성공 기준 (high-impact journal)
- ✅ 3개 L-R 축 모두 검증
- ✅ NicheNet target overlap 유의함
- ✅ 인간 데이터에서 회로 구조 재현
- ✅ UPR/G2M 제거 효과 정량 증명

---

## 다음 단계

1. **즉시 시작**: Phase 1 (데이터 다운로드)
2. **병렬 작업 가능**: Phase 2 (스코어 정의) 동시 진행
3. **결정 필요**:
   - Commander/Worker 정의 규칙 최종 확정
   - 메인 L-R 축 우선순위 (CXCL12-ACKR3 vs COL6A-SDC)
   - 논문 타깃 저널 (impact factor에 따라 검증 깊이 조절)

---

## 참고 문헌 (구현용)

### 도구 문서
- [Scanpy tutorials](https://scanpy.readthedocs.io/)
- [CellChat Python](https://github.com/sqjin/CellChat)
- [LIANA documentation](https://liana-py.readthedocs.io/)
- [NicheNet vignette](https://github.com/saeyslab/nichenetr)

### 유사 분석 논문
- Paracrine signaling in bone: PMC9714796
- Cell-cell communication in ossification: PMC9390986
- OPLL Commander-Worker model: GSE241505 (Hep Journals)
