# llm-inference-from-scratch

2026년 11월부터 12월까지 6주 동안 LLM 학습과 추론을 직접 만들고, RTX 5070 Ti 한 장에서 재 보며 정리한 저장소입니다.
작은 Transformer를 직접 학습시켜 KV 캐시와 배치 추론을 붙이고, 같은 모델과 같은 요청으로 vLLM과 비교했습니다.
뒤쪽 2주는 정밀도(BF16, FP8, INT8, INT4)에 따라 속도와 정확도가 어떻게 바뀌는지를 쟀습니다.

모든 숫자에는 조건을 같이 적었고, 원인을 못 찾은 것은 맨 아래 "미해결"에 그대로 남겼습니다.

## 측정 환경

| 항목 | 값 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5070 Ti (Blackwell, sm_120), VRAM 16 GB |
| 드라이버 | 610.88, CUDA 13.3 |
| 최대 클럭, 전력 상한 | SM 3090 MHz, 메모리 14001 MHz, 300 W (측정 중 실제 클럭은 기록하지 않음) |
| 실측 기준값 | 읽기 대역폭 843 GB/s (사양 896 GB/s), bf16 행렬곱 96 TFLOPS |
| OS | Windows + WSL2 (커널 6.18.58.1), Ubuntu 26.04.1 LTS |

파이썬 환경은 두 개를 썼고, 표마다 어느 환경인지 적었습니다.

| 환경 | 버전 | 쓴 곳 |
| --- | --- | --- |
| 과제 uv 환경 | Python 3.13.18, torch 2.11.0+cu130 | 직접 만든 모델의 학습, 생성, KV 캐시, 배치 (11/16~11/26) |
| vllm-lab venv | Python 3.12.16, torch 2.14.0+cu132, vLLM 0.34.0, lm-eval 0.4.13 | vLLM 전부, SDPA, GPU 실측, 정확도 평가 (11/23~12/8) |

## 핵심 결과

**추론 성능**

- 직접 만든 22.7M 모델은 계산도 메모리 대역폭도 아닌 **커널을 띄우는 비용**에 묶여 있었습니다. 토큰 하나에 GPU 작업 231개, 작업당 약 12.8 µs라서 합치면 토큰당 실측 시간(약 3 ms)과 맞고, GPU가 일하는 시간은 12%뿐이었습니다. 그래서 KV 캐시로 계산을 크게 줄여도 1.11~1.23배만 빨라졌습니다.
- 같은 모델과 같은 요청에서 vLLM이 2.28~3.13배 빨랐습니다. 배치 1 토큰 간격 차이 0.907 ms 중 0.830 ms(92%)가 **CUDA graph** 덕분이었습니다.
- 배치 1 decode의 토큰 간격은 0.5B부터 7B까지 **약 0.90 ms + 읽는 바이트 / 771 GB/s** 로 맞았습니다. 1.5B 모델의 정밀도 4종도 이 식으로 약 5% 안에서 예측됐습니다. 7B FP8은 실측 대역폭의 83%까지 쓰고 있었습니다.
- PyTorch SDPA의 flash 백엔드는 sm_120에서 동작했고, 길이 8,192에서 직접 짠 attention보다 18배 빨랐으며 추가 메모리는 2,120 MB에서 8.3 MB로 줄었습니다.

**정밀도와 정확도** (Qwen2.5-1.5B-Instruct)

- FP8과 INT8 가중치는 4개 과제에서 정확도가 BF16과 같았고, AWQ 4비트만 mmlu에서 2.7%p 떨어졌습니다.
- 가장 빠른 정밀도는 배치에 따라 바뀌었습니다. 배치 1에서는 AWQ 4비트, 배치 64에서는 FP8이었습니다. AWQ는 16비트로 되돌려 계산하기 때문에 배치가 커지면 계산이 읽기를 넘습니다.
- INT8 활성값 양자화가 망가지는 원인의 86%는 **첫 토큰 하나의 이상값**이었습니다. FP8은 같은 조건에서 거의 영향이 없었습니다.
- FP8은 mmlu 점수가 BF16과 같았지만 **고른 답의 약 8.8%가 바뀌었습니다.** 맞던 문제가 틀리고 틀리던 문제가 맞아서 점수에서는 서로 상쇄됐습니다.

## 무엇을 했나

| 주제 | 날짜 | 코드 | 결과 |
| --- | --- | --- | --- |
| GPT 따라 만들기, BPE 토크나이저 | 11/2~11/12 | `code/day01`, `code/day02` | `measurements/day01_karpathy_gpt.md`, `measurements/2026-11-12_tokenizer.md` |
| TinyStories로 층 2, 4, 8 모델 학습 (각 20,000스텝, 검증 손실 1.508, 1.369, 1.290) | 11/16 | 비공개 (아래 참고) | `measurements/2026-11-16_train` |
| 생성과 디코딩 (temperature, top-p) | 11/17 | 비공개 | `measurements/2026-11-17_generate.md`, `notes/2026-11-17` |
| 학습 스텝 벤치마크와 프로파일 | 11/23 | `code/profiling` | `measurements/2026-11-23_bench` |
| vLLM 첫 실행, KV 캐시 크기 손계산 대조 | 11/23 | `code/vllm` | `measurements/2026-11-23_vllm` |
| KV 캐시 구현, 정확도 검증, TTFT와 TPOT | 11/24 | `code/kv_cache` | `measurements/2026-11-24` |
| 길이 격자, 배치 추론, continuous batching, 이론 하한 | 11/26 | `code/batch`, `code/configs` | `measurements/2026-11-26` |
| 내 구현 대 vLLM 같은 조건 비교 | 11/26~11/27 | `code/vllm_compare` | `measurements/2026-11-26/vllm_compare` |
| vLLM 처리량 벤치와 서빙 벤치 | 11/30 | `code/vllm_bench` | `measurements/2026-11-30` |
| vLLM 기능별 효과, MoE, 7B FP8 | 12/1 | `measurements/2026-12-01` 안에 함께 있음 | `measurements/2026-12-01` |
| SDPA 백엔드 길이별 측정, GPU 실측 기준값 | 12/2 | `code/sdpa_bench.py`, `code/gpu_peak.py` | `measurements/2026-12-02` |
| lm-eval 기준 평가 (0.5B, 1.5B) | 12/4 | `code/eval` | `measurements/eval_base_1204.csv` |
| 정밀도 4종 속도와 정확도, 활성값 이상값 | 12/7 | `code/eval` | `measurements/quant_1207`, `measurements/eval_quant_1207.csv` |
| 레이어별 오차, perplexity, 문제별 짝 비교, greedy 출력 대조 | 12/8 | `code/eval` | `measurements/quant_1208` |

## 폴더 구조

```
code/           측정과 실험 스크립트 (주제별 폴더)
  configs/      측정 조건 설정 파일 (TOML)
measurements/   측정 결과 (대부분 날짜별 폴더, 원본 JSON과 로그)
notes/          강의와 실험 메모
```

## 다시 실행할 때

- 11/26까지의 내 구현 측정은 과제 uv 환경, 그 뒤의 vLLM과 평가는 vllm-lab 환경에서 돌렸습니다. 환경 버전은 위 표와 같습니다.
- 직접 만든 모델 코드(CS336 과제1)가 저장소에 없어서, `code/kv_cache`, `code/batch`, `code/profiling`은 이 저장소만으로는 실행되지 않습니다.
- vLLM, SDPA, 평가 스크립트는 Hugging Face 공개 모델(Qwen2.5 0.5B, 1.5B, 7B FP8 등)만 쓰므로 vllm-lab 환경에서 바로 돌릴 수 있습니다.
- 처음 vLLM을 띄울 때는 컴파일 때문에 1~2분이 걸렸습니다. 측정마다 워밍업을 따로 돌렸습니다.

## 측정에 대해 알아 둘 것

- 시간은 따로 적지 않으면 중앙값입니다. 반복 횟수는 측정마다 다르고(3~20회), 11/30 vLLM 벤치와 12/4~12/8 평가는 1회입니다. 평가는 대신 표준오차와 문제별 짝 비교로 보완했습니다.
- arc와 hellaswag는 앞 1,000문제, mmlu는 과목별 최대 1,000문제(13,508문제)로 평가했습니다.
- wikitext-2 perplexity는 학습 데이터에 Wikipedia가 들어 있을 가능성이 커서, 절댓값이 아니라 정밀도끼리 비교하는 용도로만 썼습니다.

## 미해결

- 11/26 배치 1의 이상값(10.0 ± 4.6 ms), 같은 측정이 저녁 4.5 ms 대 오전 2.9 ms로 다른 이유
- 12/1 같은 Qwen 0.5B 배치 1이 실험에 따라 2.040 ms와 2.249 ms로 10% 다른 이유 (설정 차이로 추정)
- 내 구현과 vLLM eager 모드 사이에 남는 0.97 ms (커널 수와 스텝당 잡일로 추정, 미측정)
- 12/4 0.5B arc_easy에서만 acc_norm이 acc보다 4.5%p 낮은 이유
- 12/7 FP8이 INT8 가중치보다 메모리를 0.36 GiB 더 쓰는 이유
- 12/8 양자화할수록 mmlu에서 보기 A를 더 많이 고르는 이유 (BF16 24.8% → AWQ 4비트 32.0%)

## 참고

- 직접 만든 모델 코드는 Stanford CS336 과제1을 독학으로 푼 것이라 공개하지 않았습니다.
- 공부 자료: Stanford CS336 (Spring 2025 강의 자료), Andrej Karpathy의 GPT와 토크나이저 강의, vLLM 문서와 소스, lm-evaluation-harness
