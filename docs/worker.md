# 신규·수정 공지 임베딩 Worker

크롤러가 저장한 청크 중 현재 사이트와 모델에 맞는 벡터가 없거나 본문 해시가 바뀐 항목을 처리한다. FastAPI와 독립적으로 실행한다. BE 공지 ID 발급 전에도 저장할 수 있다. 검색 시에는 BE ID가 필요하다.

[OpenRouter 설정](retrieval-provider.md)을 쓰면 로컬 모델을 불러오지 않는다. 외부 요청 재시도는 OPENROUTER_MAX_RETRIES로 설정하며 --retries는 DB 및 로컬 실행에 적용한다.

## 실행

[DB 연결과 권한](database.md)을 확인한다. Worker는 DATABASE_URL을 사용하며 TEST_DATABASE_URL을 대신 읽지 않는다. 예제의 쓰기 명령은 로컬 실습 DB에서 먼저 확인한다. 운영 주소와 인증 정보는 코드에 넣지 않는다.

```sh
# 저장 없이 미처리 건수와 제한 적용 건수만 조회한다.
uv run --locked python -m app.worker --dry-run --limit 100

# 로컬 모델 캐시와 의존성을 준비한다. 모델이 있으면 다운로드를 생략한다.
uv sync --locked --group local
uv run --locked --group local hf download Qwen/Qwen3-Embedding-0.6B

# 한 번에 최대 100개를 처리하고 종료한다.
LOCAL_EMBEDDINGS=true uv run --locked --group local python -m app.worker --limit 100

# 한 번 실행해 미처리 목록을 순회한다.
LOCAL_EMBEDDINGS=true uv run --locked --group local python -m app.worker

# 또는 매 실행이 끝나고 600초 뒤 다시 조회한다.
LOCAL_EMBEDDINGS=true uv run --locked --group local python -m app.worker --interval 600
```

정기 실행은 외부 스케줄러의 단발 명령이나 상시 프로세스의 --interval 중 하나를 선택한다. 정기 실행 시 같은 인코더를 재사용한다. 실제 모델과 API 프로세스는 메모리를 공유하지 않는다.

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| --dry-run | 꺼짐 | 읽기 전용 트랜잭션으로 건수만 조회한다. 모델을 불러오지 않는다. |
| --limit | 시작 시 미처리 수 | 한 회차에서 시도할 최대 청크 수다. 양수만 허용한다. |
| --batch-size | 32 | 한 묶음의 청크 수다. 1~100으로 설정한다. 로컬 인코더 내부 배치는 8이다. |
| --retries | 2 | 최초 시도 후 재시도 횟수다. 0~5로 설정한다. |
| --interval | 단발 | 회차 사이 대기 시간(초)이다. dry-run과 함께 쓸 수 없다. |

## 동작과 장애 처리

- 사이트와 모델별로 전용 PostgreSQL 세션의 advisory lock을 사용한다. 직접 연결 또는 세션 단위 풀링이 필요하다. 추론 중에는 트랜잭션과 행 잠금을 유지하지 않는다.
- 공지 상태가 ok인 청크만 처리한다. 미처리 목록은 공지 ID와 청크 ID 순으로 읽는다. 이미 지난 위치에서 변경된 청크는 다음 실행에서 처리한다.
- 1,024차원 벡터의 개수와 유효성을 검사한다. 개수가 다르면 묶음 전체를 제외하고, 비정상 벡터는 항목별로 제외한다. 저장 시 청크 해시와 공개 상태를 다시 확인한다.
- DB 연결 오류, 잠금 충돌, 쿼리 시간 초과, 인코더의 연결 및 시간 초과 오류에는 지수 백오프를 적용한다. 저장 재시도 시 실패한 묶음을 롤백하고 생성한 벡터를 재사용한다.
- 실패한 항목은 다음 회차에도 대상이다. 반복 실행에서는 --limit 없이 순회하면 앞쪽 실패 항목이 뒤쪽 처리량을 잠식하지 않는다. 캐시 누락이나 모델 로딩 실패 등은 환경을 확인한 뒤 재시작한다.
- 모델을 바꿀 때는 EMBEDDING_MODEL에 별도 이름을 사용하고 기존 벡터와 분리한다. 같은 이름으로 모델 버전이나 전처리만 바꾸면 자동 재생성되지 않는다.

## 출력

한 회차가 끝나면 JSON 한 줄을 출력한다. pending은 시작 시 미처리 수, selected는 시도한 수(dry-run은 예상 수), saved는 커밋된 수, stale은 원문 변경·삭제 등으로 건너뛴 수다. failed는 실패 수, retries는 재시도 횟수, seconds는 소요 시간이다. busy가 true이면 다른 Worker가 실행 중이라 조회와 저장을 건너뛰었다.

단발 실행의 종료 코드는 정상 또는 잠금 경합 시 0, 처리 실패 시 1, CLI 설정 오류나 필수 설정 누락 시 2다. DB 연결이 끊기면 정기 실행은 다음 회차에 새 세션으로 다시 시도한다.

회차 도중 예외나 취소를 감지하면 같은 통계에 `"status": "interrupted"`와 `error`를 추가해 즉시 출력한다. 오류 종류만 기록한다. `saved`에는 커밋을 확인한 배치만 포함한다. 처리 중이던 항목은 `selected`에 포함되지만 저장 또는 실패 여부가 확정되지 않아 합계가 다를 수 있다. 다음 회차에는 통계를 초기화하고 DB에서 미처리 대상을 다시 조회한다. 이 통계는 표준 출력에 남기며, 프로세스 강제 종료나 전원 차단 시에는 출력이 보장되지 않는다.
