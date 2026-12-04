# AI를 활용한 공중화장실 소변기 선택 행동 패턴 분석
AI+X: 딥러닝 기말 프로젝트 

## 목차
1. Proposal
2. Datasets
3. Methodology
4. Evaluation & Analysis
5. Related Work
6. Conclusion

## I. Proposal

### 연구 동기
공중화장실에서 사람들은 여러 개의 소변기 중 하나를 선택한다. 이때 단순히 비어 있는 소변기를 선택하는 것이 아니라, 출입구와의 거리나 주변 소변기가 사용중인지 등 여러 가지 상황을 고려할 수 있다.

예를 들어, 어떤 사람은 출입구에서 가장 가까운 소변기를 선호할 수 있고, 다른 사람은 주변에 다른 이용자가 없는 소변기를 선택하려 할 수 있다. 또한 화장실이 혼잡한 상황에서는 평소와 다른 선택을 할 수도 있다.

이처럼 일상적인 행동에도 사람마다 서로 다른 선택 경향이 존재할 수 있다는 점에 관심을 갖게 되었다.

![공중화장실 소변기 선택 상황](./그림2.jpeg)

*그림 1. 공중화장실 이용자의 소변기 선택 상황*

본 프로젝트에서는 가상의 공중화장실 환경을 구성하고, 가상 이용자들의 소변기 선택 행동을 시뮬레이션하여 데이터를 생성하고자 한다. 이후 인공지능을 활용해 비슷한 선택 특성을 가진 이용자들을 분류하고, 어떤 행동 유형이 나타나는지 살펴보고자 한다.

### 연구 목표
- 소변기별 이용 빈도 분석
  - 소변기 중 어떤 위치가 상대적으로 많이 선택되는지 확인한다.
  
- 상황에 따른 선택 행동 분석
  - 출입구와의 거리, 주변 소변기의 점유 상태, 전체 혼잡도에 따라 이용자의 선택이 어떻게 달라지는지 살펴본다.
  
- 이용자 행동 패턴 분류
  - K-Means 알고리즘을 활용하여 비슷한 선택 특성을 가진 이용자들을 그룹으로 분류한다.
  
- 행동 패턴 시각화 및 해석
  - PCA를 활용하여 분석 결과를 시각화하고, 각 그룹이 어떤 선택 경향을 보이는지 비교한다.


# II. Datasets

## 0. 시뮬레이션의 기본 규칙 (Simulation Rules)

이번 프로젝트에서는 학생들이 화장실에 도착해 소변기를 선택하고 이용을 마치는 과정을 컴퓨터로 재현한다. 이를 위해 다음과 같은 규칙을 설정한다.

① 화장실 구조

화장실에는 총 5개의 소변기가 일렬로 배치되어 있다.

소변기에는 출입구에서 가까운 순서대로 1번부터 5번까지 번호를 부여한다.

각 소변기는 사용 중 또는 비어 있음 중 하나의 상태를 가진다.

② 학생들의 방문

가상의 학생 100명이 각각 20번씩 화장실을 방문한다.

총 2,000번의 방문 기록을 생성한다.

각 방문 시간은 정규분포를 기반으로 무작위 생성한다.

학생들의 방문은 생성된 시간 순서대로 진행된다.

③ 소변기 선택

학생이 도착하면 현재 비어 있는 소변기들을 확인한다.

이미 사용 중인 소변기는 선택할 수 없다.

학생은 출입구와의 거리와 바로 옆 소변기의 점유 상태를 고려하여 빈 소변기 중 하나를 선택한다.

학생마다 두 조건을 중요하게 생각하는 정도는 다르게 설정한다.

따라서 동일한 상황에서도 학생에 따라 서로 다른 소변기를 선택할 수 있다.

④ 이용 및 점유 상태

학생이 소변기를 선택하면 해당 소변기는 즉시 사용 중으로 변경된다.

학생마다 이용 시간이 부여되며, 이용을 마치면 소변기는 다시 비어 있음으로 변경된다.

새로운 학생이 도착하면 이전 학생들의 이용 상태가 반영된 상태에서 소변기를 선택한다.

모든 소변기가 사용 중이라면 빈 소변기가 생길 때까지 기다린다.

대기 중인 학생이 여러 명이면 먼저 기다리기 시작한 학생부터 빈 소변기를 선택한다.

⑤ 시뮬레이션 반복

학생의 도착, 소변기 선택, 이용 종료에 따라 점유 상태를 계속 갱신한다.

이 과정을 모든 학생의 방문이 끝날 때까지 반복한다.

각 방문에서 발생한 선택과 점유 상태를 기록한다.

## 1. 소변기 선택에 영향을 주는 요소 (Simulation variables)

본 프로젝트에서는 이용자가 소변기를 선택할 때 다음 세 가지 요소를 고려하도록 설정하였다.

| Feature | 설명 |
|---|---|
| Entrance Distance | 출입구에서 각 소변기까지의 거리 |
| Occupancy Status | 각 소변기가 현재 사용 중인지 여부 |
| Overall Congestion | 화장실 전체 소변기 중 사용 중인 소변기의 비율 |

### ① 출입구와의 거리 (Entrance Distance)

각 소변기는 출입구로부터 서로 다른 거리에 위치한다고 가정한다.

이용자는 출입구에서 가까운 소변기를 선택할 수도 있고, 조금 더 먼 소변기를 선택할 수도 있다. 이를 통해 거리가 소변기 선택에 미치는 영향을 분석한다.

### ② 개별 소변기의 점유 상태 (Occupancy Status)

이용자가 화장실에 도착했을 때 각 소변기가 사용 중인지 확인한다.

각 소변기의 상태는 다음과 같이 구분한다.

- 0: 비어 있음
- 1: 사용 중

이용자는 이미 사용 중인 소변기를 선택할 수 없으며, 비어 있는 소변기 중 하나를 선택한다. 또한 주변 소변기의 점유 상태에 따라 선택이 달라질 수 있도록 설정한다.

### ③ 전체 혼잡도 (Overall Congestion)

전체 혼잡도는 화장실에 설치된 5개의 소변기 중 현재 사용 중인 소변기의 비율을 의미한다.

예를 들어, 5개 중 2개가 사용 중이라면 전체 혼잡도는 40%이다.

전체 혼잡도는 개별 소변기의 점유 상태를 바탕으로 계산하며, 이용자의 방문 시간과 이용 시간이 서로 겹치는 정도에 따라 달라진다.

따라서 시간대별 방문 패턴과 이용 시간을 함께 고려하여 화장실 전체의 혼잡도를 시뮬레이션한다.

## 2. 시간대별 방문 패턴 (Time Distribution)

대학 캠퍼스에서는 수업 시간과 공강 시간에 따라 화장실 이용자가 몰리는 정도가 달라질 수 있다.

본 프로젝트에서는 점심시간인 12시부터 1시 사이에 이용자가 집중되고, 오후 4시부터 5시 사이에는 이용량이 감소하는 상황을 가정하였다.

이러한 시간대별 방문 패턴을 표현하기 위해 정규분포(Normal Distribution)를 사용한다.

### ① 정규분포란?

정규분포는 특정한 평균을 중심으로 데이터가 모이고, 평균에서 멀어질수록 데이터의 빈도가 줄어드는 분포이다.

예를 들어, 학생들의 화장실 방문 시간이 점심시간에 집중된다고 가정하면 12시 30분 근처에 방문하는 사람이 많고, 오전이나 오후로 갈수록 방문하는 사람이 적어지는 형태를 생각할 수 있다.


### ② 정규분포를 사용하는 이유

대학 생활에서는 수업 종료 시간, 공강 시간, 개인 일정 등 여러 요인이 화장실 방문 시간에 영향을 준다.

이러한 여러 요인의 영향을 단순화하여, 특정 시간대를 중심으로 이용자가 모이는 상황을 표현하기 위해 정규분포를 선택하였다.

또한 여러 독립적인 요인이 합쳐지는 현상은 중심극한정리(Central Limit Theorem)를 통해 정규분포와 연결하여 이해할 수 있다.

다만 실제 대학생들의 방문 시간이 반드시 정규분포를 따른다는 의미는 아니며, 본 프로젝트에서 사용하는 정규분포는 시뮬레이션을 위한 가정이다.

### ③ 방문 시간 생성 모델

이용자의 방문 시간은 다음과 같은 정규분포를 이용하여 생성한다.

- 평균: 12시 30분으로 고정
- 표준편차(σ): 방문 시간이 평균으로부터 퍼지는 정도를 조절하는 변수
- 적용 시간 범위: 오전 8시 ~ 오후 6시

표준편차를 조절하면 다음과 같은 차이가 나타난다.

**표준편차가 작은 경우**

방문 시간이 12시 30분 근처에 집중된다. 많은 이용자가 비슷한 시간에 도착하므로 이용 시간 구간이 서로 겹칠 가능성이 높아지고, 동시에 사용 중인 소변기가 많아질 것으로 예상된다.

**표준편차가 큰 경우**

방문 시간이 오전과 오후로 더 넓게 분산된다. 이용자들의 도착 시간이 서로 달라지면서 이용 시간 구간이 겹치는 정도가 감소하고, 혼잡도도 낮아질 것으로 예상된다.

<iframe
  src="./normal-distribution.html"
  width="100%"
  height="650"
  style="border: none;"
  title="방문 시간 정규분포 시뮬레이션">
</iframe>

### ④ 큰수의 법칙과 데이터 생성

동전을 던지면 앞면과 뒷면이 나올 확률은 각각 50%이다. 그렇다면 동전을 10번 던졌을 때 앞면이 정확히 5번 나올까?

반드시 그렇지는 않다. 앞면이 3번 나올 수도 있고, 7번 나올 수도 있다. 동전을 던지는 횟수가 적으면 실제 결과가 이론적인 확률과 크게 달라질 수 있기 때문이다.

하지만 동전을 10번, 100번, 10,00번으로 계속 던진다면 어떻게 될까?


![동전 던지기 횟수에 따른 앞면 비율 비교](./동전던지기_10_100_1000_비교_문구수정.png)

*그림. 동전 던지기 횟수가 증가할수록 앞면 비율이 50% 부근에 집중되는 모습*

이처럼 같은 확률을 가진 독립적인 시행을 충분히 많이 반복하면 실제 결과의 평균이 이론적인 평균에 가까워지는 현상을 큰수의 법칙(Law of Large Numbers)이라고 한다.

이 원리는 본 프로젝트의 데이터 생성 과정에도 적용할 수 있다.

우리는 정규분포를 이용해 가상 이용자들의 화장실 방문 시간을 무작위로 생성한다. 처음에는 생성된 방문 시간의 분포가 우리가 설정한 정규분포와 다르게 나타날 수 있다.

그러나 충분히 많은 방문 기록을 생성하면 각 시간대에 방문하는 이용자의 비율이 정규분포에서 예상하는 확률에 가까워지는 경향이 나타난다.

따라서 본 프로젝트에서는 총 2,000건의 방문 기록을 생성하고, 표준편차를 변화시키면서 방문 시간의 집중 정도와 화장실 혼잡도의 관계를 분석하고자 한다.

단, 큰수의 법칙은 정규분포 자체를 만들어 주는 원리가 아니라, 설정한 확률분포에서 충분한 데이터를 생성했을 때 관찰된 비율이 이론적인 확률에 가까워지는 이유를 설명하는 원리이다.

## 3. 데이터 생성 환경 (Dataset Overview)

본 프로젝트에서는 한양대학교 서울캠퍼스의 남학생 재학생을 가상의 이용자 집단으로 설정하였다.

실제 학생들의 개인정보나 화장실 이용 기록을 수집하는 대신, 가상의 이용자 100명을 생성하고 각 이용자가 20회씩 화장실을 방문하는 상황을 시뮬레이션한다.

화장실은 소변기 5개가 일렬로 배치된 남자 화장실로 가정하였다.

| 항목 | 설정 |
|---|---|
| 분석 대상 | 한양대학교 서울캠퍼스 남학생을 가정한 가상 이용자 |
| 이용자 수 | 100명 |
| 1인당 방문 횟수 | 20회 |
| 전체 이용 기록 | 2,000건 |
| 소변기 개수 | 5개 |

## 4. 이용 기록 데이터 (Visit Dataset)

각 이용자의 방문 상황을 개별적으로 기록하여 총 2,000건의 데이터를 생성한다.

각 데이터에는 이용자의 방문 시간, 당시 소변기의 점유 상태, 선택한 소변기 및 이용 시간 등의 정보가 포함된다.

| Feature | 설명 |
|---|---|
| user_id | 가상 이용자를 구분하는 고유 번호 |
| visit_id | 개별 방문 기록 번호 |
| visit_time | 화장실에 도착한 시간 |
| time_slot | 방문 시간대 |
| occupied_1 ~ occupied_5 | 각 소변기의 점유 상태 (0: 비어 있음, 1: 사용 중) |
| occupied_count | 이용자가 도착했을 때 사용 중인 소변기의 개수 |
| occupancy_rate | 전체 소변기 중 사용 중인 소변기의 비율 |
| selected_urinal | 최종적으로 선택한 소변기 번호 (1~5) |
| selected_distance | 출입구에서 선택한 소변기까지의 거리 |
| adjacent_occupied | 선택한 소변기의 인접 소변기 점유 여부 |
| usage_duration | 소변기를 이용한 시간 |
| waiting_time | 도착 후 소변기를 선택하기까지 기다린 시간 |

소변기의 점유 상태는 다른 이용자의 이용 시간이 서로 겹치는지를 기준으로 계산한다. 모든 소변기가 사용 중인 경우에는 빈 소변기가 생길 때까지 기다리는 상황을 고려한다.

## 5. 이용자별 행동 특성 (User Feature Dataset)

개별 방문 기록만으로는 이용자마다 반복적으로 나타나는 선택 경향을 비교하기 어렵다.

따라서 각 이용자의 20회 방문 기록을 바탕으로 행동 특성을 계산하고, 이를 별도의 데이터셋으로 구성한다.

| Feature | 설명 | 분석 목적 |
|---|---|---|
| avg_distance | 선택한 소변기까지의 평균 거리 | 가까운 위치를 선호하는 경향 |
| adjacent_avoidance_rate | 인접 소변기를 피할 수 있는 상황에서 다른 이용자와 떨어진 소변기를 선택한 비율 | 주변 이용자를 회피하는 경향 |
| nearest_selection_rate | 가장 가까운 빈 소변기를 선택한 비율 | 거리 중심의 선택 경향 |

이러한 Feature를 통해 이용자마다 서로 다른 선택 행동을 수치적으로 비교할 수 있다.

## 6. 데이터 활용 목적 (Data Usage)

생성된 데이터는 두 가지 목적으로 활용한다.

**① 시간대별 혼잡도 분석**

정규분포의 표준편차를 조절하여 이용자들의 방문 시간이 집중되거나 분산되는 상황을 구현한다. 이후 동시에 사용 중인 소변기의 개수와 점유율을 계산하여 시간대별 혼잡도 변화를 분석한다.

**② 이용자 행동 패턴 분석**

100명의 이용자별 행동 특성을 정리한 User Feature Dataset에 K-Means 알고리즘을 적용한다. 이를 통해 비슷한 소변기 선택 경향을 가진 이용자들을 그룹으로 분류하고 각 그룹의 특징을 비교한다.

분석에 앞서 각 Feature의 크기와 단위 차이를 줄이기 위해 데이터 표준화를 진행한다.

## 7. 데이터셋의 한계 (Limitations)

본 프로젝트에서 생성한 데이터는 실제 한양대학교 학생들의 화장실 이용 기록이 아닌 가상 시뮬레이션 데이터이다.

시간대별 이용 패턴과 개인별 선택 성향은 시뮬레이션을 위해 설정한 가정에 기반한다. 따라서 분석 결과를 실제 한양대학교 학생들의 행동 특성으로 일반화할 수는 없다.

본 프로젝트의 목적은 이러한 가상의 환경에서 다양한 소변기 선택 행동을 구현하고, 인공지능을 활용하여 그 안에 나타나는 행동 패턴을 분석하는 데 있다.
## III. Methodology(K-Means 알고리즘 소개/적용방법)

1. K-means 알고리즘 원리:
2. 프로젝트에 적용 방법: 

## IV. Evaluation & Analysis
실험가상 이용자 100명 -> 인당 20번 (소변기 4개 일렬 배치)

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

N_USERS = 100
VISITS_PER_USER = 20
N_URINALS = 4
SEED = 2026
OUTPUT_DIR = Path(__file__).resolve().parent
rng = np.random.default_rng(SEED)

distances = np.arange(1, N_URINALS + 1, dtype=float)
records = []
for user_id in range(1, N_USERS + 1):
    distance_weight = float(rng.uniform(0.1, 1.8))
    privacy_weight = float(rng.uniform(0.0, 3.0))
    for visit in range(1, VISITS_PER_USER + 1):
        busy = bool(rng.random() < 0.4)
        occupancy_probability = 0.60 if busy else 0.20
        occupied = rng.random(N_URINALS) < occupancy_probability

        # Model immediate choice among free urinals only; no waiting model.
        # Resample a rare fully occupied scene, so a legal choice exists.
        while occupied.all():
            occupied = rng.random(N_URINALS) < occupancy_probability

        adjacent_occupied = np.array([
            int((j > 0 and occupied[j-1]) or
                (j < N_URINALS-1 and occupied[j+1]))
            for j in range(N_URINALS)
        ])

        scores = -distance_weight * distances - privacy_weight * adjacent_occupied
        scores[occupied] = -np.inf
        # Softmax expresses stochastic choice; it does not learn from real people.
        free = ~occupied
        shifted = scores[free] - max(scores[free])
        probs = np.exp(shifted) / np.exp(shifted).sum()
        selected = int(rng.choice(np.flatnonzero(free), p=probs))
        nearest_free = int(np.flatnonzero(free)[0])

        records.append({
            "user_id": user_id,
            "visit": visit,
            "busy_period": int(busy),
            "occupied_1": int(occupied[0]),
            "occupied_2": int(occupied[1]),
            "occupied_3": int(occupied[2]),
            "occupied_4": int(occupied[3]),
            "occupied_count": int(occupied.sum()),
            "selected_urinal": selected + 1,
            "selected_distance": int(distances[selected]),
            "selected_adjacent_occupied": int(adjacent_occupied[selected]),
            "chose_nearest_available": int(selected == nearest_free),
        })

visits = pd.DataFrame.from_records(records)
summary = (
    visits.groupby("user_id", as_index=False)
    .agg(
        mean_selected_distance=("selected_distance", "mean"),
        adjacent_occupied_choice_rate=("selected_adjacent_occupied", "mean"),
        nearest_available_choice_rate=("chose_nearest_available", "mean"),
        mean_occupied_count=("occupied_count", "mean"),
    )
)

visits.to_csv(OUTPUT_DIR / "synthetic_visits.csv", index=False, encoding="utf-8-sig")
summary.to_csv(OUTPUT_DIR / "user_features.csv", index=False, encoding="utf-8-sig")

counts = visits["selected_urinal"].value_counts().reindex(range(1, N_URINALS+1), fill_value=0)
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.bar(counts.index.astype(str), counts.values)
ax.set(xlabel="Urinal number (1 = nearest entrance)", ylabel="Number of visits",
       title="Synthetic urinal selection frequency")
for i, c in enumerate(counts.values):
    ax.text(i, c+8, f"{c} ({100*c/len(visits):.1f}%)", ha="center", fontsize=9)
ax.set_ylim(0, max(counts)*1.15)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "urinal_frequency.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.scatter(summary["mean_selected_distance"],
           summary["adjacent_occupied_choice_rate"], alpha=0.7, s=28)
ax.set(xlabel="Average chosen distance (1–4)",
       ylabel="Fraction choosing next to occupied urinal",
       title="Synthetic user behavior features (100 users)")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "behavior_features.png", dpi=180)
plt.close(fig)

assert len(visits) == N_USERS*VISITS_PER_USER
assert len(summary) == N_USERS
assert all(visits.apply(lambda r: r[f"occupied_{int(r['selected_urinal'])}"] == 0, axis=1))
print("Generated synthetic visits:", len(visits))
print("Generated user feature rows:", len(summary))
print("Selections per urinal:", counts.to_dict())
print("Files saved in:", OUTPUT_DIR)


결과: https://chatgpt.com/s/w_6b04253b78e0819192f3e3d5cead6f5d
분석: 입구에서 가장 가까운 소변기 1번 선택이 963/2000 비율로 많았음 -> 행동 패턴 분석은 아직 미완료

## V. Related Work

관련 연구 및 참고 문헌을 조사할 예정.

## VI. Conclusion

최종 실험 결과와 한계점을 정리할 예정.
