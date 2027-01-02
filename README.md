# KAU 공지 챗봇 AI

[BE](https://github.com/4factorial/BE)의 `RagClient`와 연결할 검색·추론 코드와 평가 도구를 관리한다. [crawler](https://github.com/4factorial/crawler)는 공지와 첨부파일을 수집한다.

[AI API 명세](docs/api.md)에서 요청 예시와 BE 환경변수를 확인할 수 있다. 현재 Qwen3 임베딩은 선택적으로 실행할 수 있다. 공지 분류와 신청 정보는 [공지 사전 구조화](docs/notice-analysis.md)에서 처리한다. 답변 생성은 [Gemma 4 연동 및 실행 방법](docs/answer-generation.md)을 참고한다.

## 답변 생성 모델 선택

기본 설정은 `ANSWER_MODE=off`, `LLM_PROVIDER=ollama`다. 기존 로컬 구성은 그대로 동작한다. 모델 호출을 OpenRouter로 전환하려면 AI 서버에 `LLM_PROVIDER=openrouter`, `ANSWER_MODE=hybrid`, 별도 비밀 변수 `OPENROUTER_API_KEY`를 설정하고 재시작한다. BE는 기존 `AI_API_KEY`를 사용한다. 요청에 따라 학생 질문과 공지 발췌문이 외부로 전송되고 비용이 발생할 수 있다. [전환 방법, 전송 범위와 비용 기록](docs/answer-generation.md#외부-모델로-전환)을 먼저 확인한다.

## AI 서버 실행

Python 3.12와 uv를 사용한다. 아래 명령은 현재 터미널에서만 쓸 키를 생성한다. BE와 연결할 때는 두 서비스에 동일한 키를 설정한다.

```sh
export AI_API_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8001 --no-access-log
```

다른 터미널에서 `curl http://127.0.0.1:8001/health`로 상태를 확인한다. API 문서는 `http://127.0.0.1:8001/docs`에서 볼 수 있다. 키가 없으면 내부 POST 요청에 503을 반환한다.

### BE 답변 요청

BE의 `AI_BASE_URL`에 `http://127.0.0.1:8001/v1`처럼 `/v1`까지 지정한다. `POST /v1/answer`는 대화방에서 선택한 `board`(`general` 또는 `academic`)를 답변 서비스에 전달한다. 전체 공지는 생략하거나 `null`을 보낸다. 기본값 `ANSWER_MODE=off`에서는 답변 서비스를 주입하지 않으면 503을 반환한다. 로컬 DB와 Ollama를 준비한 뒤 `ANSWER_MODE=hybrid`로 검색·계산·생성을 연결할 수 있다. [요청과 응답 예시](docs/api.md#답변)를 참고한다.

모집 중인 공지를 찾는 질문은 [개방형 목록 검색과 한국 시각 판정](docs/open-list.md)을 참고한다.

### 외부 임베딩과 리랭커

[OpenRouter 검색 설정과 검증](docs/retrieval-provider.md)을 참고한다. `EMBEDDING_PROVIDER`와 `RERANKER_PROVIDER`는 서로 독립적이다. 기본 설정은 외부 요청을 보내지 않는다. 모델을 바꿀 때는 새 모델로 문서 벡터를 만든 뒤 검색 설정을 전환한다.

### 로컬 Qwen3 임베딩

기본 서버를 중지하고 키를 설정한 터미널에서 실행한다. 모델을 이미 캐시했다면 다운로드 명령은 생략한다. 서버를 시작할 때 모델을 메모리에 올리고 이후 요청에서 재사용한다. 모델이 없으면 서버가 시작되지 않는다.

```sh
uv sync --locked --group local
uv run --locked --group local hf download Qwen/Qwen3-Embedding-0.6B
LOCAL_EMBEDDINGS=true uv run --locked --group local uvicorn app.main:app --host 127.0.0.1 --port 8001 --no-access-log
```

`.env.example`을 참고한다. `EMBEDDING_DEVICE`는 auto, mps, cuda, cpu 중 하나를 선택한다. 기본 설치에서는 로컬 모델 의존성을 제외한다. 리눅스에서는 `uv.lock`이 CPU용 torch를 설치한다. 리눅스 GPU 서버에서 실행하려면 `pyproject.toml`의 `tool.uv.sources`를 바꾼다.

## Docker와 Railway

`Dockerfile`은 임베딩과 재정렬을 OpenRouter로 호출하는 이미지를 만든다. 로컬 모델과 torch는 포함하지 않으므로 `LOCAL_EMBEDDINGS`를 켜지 않는다. `EMBEDDING_PROVIDER`와 `RERANKER_PROVIDER`의 기본값이 `openrouter`이고, `OPENROUTER_API_KEY`가 없으면 서버가 시작되지 않는다. 키 없이 실행하려면 `EMBEDDING_PROVIDER=local`, `RERANKER_MODE=off`, `ANSWER_MODE=off`로 키워드 검색만 사용한다.

```sh
docker build -t kau-ai .
docker run --rm -p 127.0.0.1:8001:8001 -e AI_API_KEY -e OPENROUTER_API_KEY \
  -e RERANKER_MODE=adaptive -e ADAPTIVE_CANDIDATES=10 kau-ai
```

Railway는 루트의 `Dockerfile`로 빌드한다. 환경변수는 [.env.example](.env.example)을 참고해 서비스의 Variables에 설정한다. 재정렬은 `RERANKER_MODE`를 `fixed`나 `adaptive`로 설정해야 호출한다. Healthcheck Path를 `/health`로 지정하면 준비되기 전에는 이전 배포가 계속 응답한다.

같은 이미지로 [Worker](docs/worker.md)를 실행해 공지 벡터를 저장한다. 벡터가 없으면 검색은 키워드만 사용한다.

```sh
docker run --rm -e DATABASE_URL -e OPENROUTER_API_KEY kau-ai python -m app.worker --dry-run
```

## 데이터베이스

[PostgreSQL 및 pgvector 설정](docs/database.md)을 참고한다. DATABASE_URL을 생략하면 DB 없이 실행할 수 있다. 연결 상태는 인증 후 GET /v1/health/database에서 확인한다.

## 공지 근거 검색

[Adaptive Hybrid RAG 검색](docs/retrieval.md)은 제목이 포함된 본문 및 첨부 청크에서 공지별 근거를 뽑는다. DB 연결과 BE 공지 ID가 필요하다. LOCAL_EMBEDDINGS를 끄면 BM25만 사용한다. 아래 예시는 서버와 같은 키를 설정한 터미널에서 실행한다.

```sh
curl -fsS http://127.0.0.1:8001/v1/search \
  -H "Authorization: Bearer $AI_API_KEY" \
  --json '{"question":"신청 가능한 교내 공모전 목록","board":"general"}'
```

### 질문 의도 및 검색 조건

`QUERY_MODE=off`는 기존 검색을 유지한다. 규칙만 쓸 때는 `rules`, 조건 대조와 다중 의도를 함께 사용할 때는 `multi`를 선택한다. 형태소 분석은 별도 의존성 그룹 `morphology`가 필요하다. [설정, 응답, 500문항 실험 결과](docs/query-understanding.md)를 참고한다.

### BGE 재정렬

기본값은 `RERANKER_MODE=off`다. 로컬 DB와 인증 키를 설정한 뒤 아래 명령으로 고정 후보 수를 시험할 수 있다. Qwen3를 함께 쓰려면 위의 임베딩 모델도 준비하고 `LOCAL_EMBEDDINGS=true`를 설정한다.

```sh
uv run --locked --group local hf download BAAI/bge-reranker-v2-m3 --include '*.json' '*.model' 'model.safetensors'
RERANKER_MODE=fixed RERANKER_CANDIDATES=20 uv run --locked --group local uvicorn app.main:app --host 127.0.0.1 --port 8001 --no-access-log
```

`RERANKER_MODE=adaptive`는 목록·비교 질문에만 적용한다. [후보 수와 응답 필드](docs/retrieval.md#bge-재정렬)를 참고한다.

## 공지 계산 및 비교

`POST /v1/reason`은 질문과 한국 기준 날짜를 받아 공지별 근거와 계산 결과를 반환한다. 기간과 수치 계산, 대상별 보완 검색, 여러 공지 비교 및 목록 선별을 지원한다. [요청 예시와 판단 보류 기준](docs/reasoning.md)을 참고한다. 자연어 답변은 `POST /v1/answer`로 요청한다.

### 계산 근거 확장

`EVIDENCE_RECOVERY=adaptive`로 실행하면 공지의 날짜·시각이나 계산 근거가 부족할 때 인접 청크, 원문, 첨부파일을 확인한다. 기본값은 `off`다. [검색 범위와 출처 추적, 1,200문항 평가](docs/evidence-recovery.md)를 참고한다.

### 질문과 계산 대상 연결

`ENTITY_LINKING=adaptive`를 설정하면 제목을 생략한 날짜·숫자 질문에서 검색 후보를 비교해 계산할 공지를 찾는다. 기본값은 `off`다. [실행 설정과 1,600문항 비교 결과](docs/entity-linking.md)를 참고한다.

## 자동 임베딩 Worker

[Worker 실행 문서](docs/worker.md)를 참고한다. DATABASE_URL을 설정하고 아래 명령으로 먼저 대상 수를 확인한다.

```sh
uv run --locked python -m app.worker --dry-run
```

실제 저장은 `EMBEDDING_PROVIDER=openrouter`와 키, 또는 LOCAL_EMBEDDINGS=true와 로컬 모델 캐시가 필요하다. --interval을 지정하면 주기적으로 변경분을 처리한다.

## 오프라인 답변 평가

저장한 답변과 정답 기준으로 7개 채점 방식을 비교한다. 실행 방법과 표본 검토 기준은 [답변 평가 문서](docs/answer-evaluation.md)를 참고한다.

## 테스트

```sh
uv sync --locked
uv run ruff check .
uv run pytest
```

테스트 DB가 없으면 pgvector 테스트만 건너뛴다. CI는 push와 PR마다 PostgreSQL 16과 pgvector를 실행해 합성 1,024차원 벡터의 코사인 거리 순서를 확인한다. 실제 모델, GPU, 운영 DB는 필요 없다.

로컬에서 DB 테스트까지 실행하려면 아래 명령으로 일회용 컨테이너를 만든다. DB가 준비된 뒤 테스트한다.

```sh
docker run --rm -d --name kau-ai-test -p 127.0.0.1:55432:5432 \
  -e POSTGRES_USER=ai_test -e POSTGRES_PASSWORD=ai_test -e POSTGRES_DB=ai_test \
  pgvector/pgvector:pg16
docker exec kau-ai-test pg_isready -U ai_test -d ai_test
TEST_DATABASE_URL=postgresql://ai_test:ai_test@127.0.0.1:55432/ai_test uv run pytest
docker stop kau-ai-test
```

## 브랜치와 커밋

| 브랜치 | 용도 |
| --- | --- |
| `main` | 배포용. `develop`에서 PR로만 합친다 |
| `develop` | 배포 전 통합. 작업 브랜치에서 PR로만 합친다 |
| `유형/작업명` | 작업 브랜치 |

- 작업 브랜치는 `develop`에서 만들고, 이름은 `유형/작업명`으로 짓는다. 작업명은 영어 소문자와 하이픈으로 쓴다.

| 유형 | 용도 | 예 |
| --- | --- | --- |
| `feat/` | 기능 추가 | `feat/hybrid-search` |
| `fix/` | 버그 수정 | `fix/deadline-boundary` |
| `refactor/` | 동작 변화 없는 구조 변경 | `refactor/rag-pipeline` |
| `test/` | 테스트 | `test/vector-search` |
| `docs/` | 문서 | `docs/readme` |
| `chore/` | 설정·의존성 | `chore/project-setup` |

- PR은 merge commit으로 합친다. rebase, squash, force push는 하지 않는다.
- PR 전에 `ruff check`와 `pytest`를 통과시킨다.
- 커밋 메시지는 `타입: 한국어 요약` 한 줄로 쓴다. 타입은 `feat`, `fix`, `refactor`, `test`, `chore`다.

예를 들어 `feat: 공지 벡터 검색 구현`처럼 쓴다. 문서 작업은 `docs/` 브랜치에서 진행하고 커밋은 BE의 다섯 타입 중 작업 성격에 맞게 고른다.

## 이슈와 PR

- 기능 요청, 오류 및 오답 신고, AI 성능 실험 중 맞는 양식을 선택한다.
- PR 제목도 커밋 형식으로 작성한다. [PR 양식](.github/pull_request_template.md)에 작업 내용, 확인 방법, 참고 사항을 적는다.
- 모델이나 검색 방식을 바꾸면 같은 데이터셋과 환경에서 전후 결과를 비교한다. 재현에 필요한 버전과 집계 수치를 남긴다.
- 평가 정답은 추론과 분리한다. 공개 이슈, 커밋, PR, CI 로그에 원문, 개인정보, 비밀값, 모델 가중치, 평가 문항과 정답을 올리지 않는다.
