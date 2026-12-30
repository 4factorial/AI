# PostgreSQL과 pgvector 연동

[크롤러의 저장 규격](https://github.com/4factorial/crawler/blob/254ac0eddeb204fdb447b97af8f2c5163c51d5f/postgres_store.py)과 [BE의 공지 ID](https://github.com/4factorial/BE/blob/b396739f9e2bf78a36d92d6a5ff9d279a5172d9b/app/models/analysis_record.py)를 사용한다. AI 앱은 스키마를 만들거나 변경하지 않는다.

## 연결

| 변수 | 의미 | 기본값 |
| --- | --- | --- |
| DATABASE_URL | psycopg용 PostgreSQL 접속 주소 | 비어 있으면 DB 비활성 |
| DATABASE_POOL_SIZE | 프로세스당 최대 연결 수 | 4 |
| DATABASE_TIMEOUT_SECONDS | 연결 대기, 접속 및 개별 SQL 제한 시간 | 각 5초 |
| CRAWL_SOURCE_ID | 검색할 사이트 | kau-main |
| EMBEDDING_MODEL | 저장 및 조회에 사용할 모델 이름 | Qwen/Qwen3-Embedding-0.6B |

런타임에는 PostgreSQL 16에 vector 확장을 설치하고 크롤러 초기화와 BE 마이그레이션을 먼저 완료한다. DATABASE_URL에는 postgresql:// 형식의 주소를 사용한다. 연결 풀은 FastAPI 시작 시 열고 종료 시 닫는다. 풀은 요청 시 연결을 만든다. TEST_DATABASE_URL은 테스트 전용이다.

## 권한과 상태 확인

- 서비스 계정은 crawl, public 스키마에 USAGE, crawl.notices, crawl.chunks, crawl.embeddings, public.notice_analyses에 SELECT가 필요하다.
- 저장 시 crawl.embeddings에 INSERT와 UPDATE가 필요하다. FOR SHARE로 청크를 잠그려면 PostgreSQL에서 crawl.chunks의 한 열 이상에 UPDATE 권한이 필요하다. AI 코드는 청크를 변경하지 않는다. 운영 권한은 팀과 협의한다.
- GET /health는 프로세스를 확인한다. GET /v1/health/database는 Bearer 인증 후 연결, 조회 대상 테이블·열, pgvector 함수와 연산자를 확인한다. 쓰기 권한과 색인 완성 여부는 검사하지 않는다.
- DB 설정 누락 또는 연결·스키마 오류 시 DB 상태 API는 503을 반환한다.

## 사용 예시

아래는 후속 Worker에서 한 배치를 처리하는 예다. 추론 중에는 DB 연결을 반납한다.

```python
import asyncio

async def index_batch(database, encoder):
    async with database.repository() as repo:
        chunks = await repo.pending_chunks()
    if not chunks:
        return 0
    vectors = await asyncio.to_thread(encoder.encode, [c.body for c in chunks])
    saved = 0
    async with database.repository() as repo:
        for chunk, vector in zip(chunks, vectors, strict=True):
            saved += await repo.put_embedding(chunk, vector)
    return saved

async def retrieve(database, query_vector):
    async with database.repository() as repo:
        return await repo.search(query_vector, limit=5)
```

- pending_chunks는 상태가 ok인 공지에서 현재 모델의 유효한 벡터가 없는 청크를 기본 64개까지 가져온다. 작업 예약 기능은 없다.
- put_embedding은 청크 해시를 다시 확인하고 한 트랜잭션 안에서 벡터를 저장한다. 수정·삭제됐거나 검수 상태인 경우 False를 반환한다. 워커는 다음 배치에서 다시 조회한다.
- search는 같은 사이트, 모델명, 1,024차원, 현행 청크 해시만 비교한다. 코사인 유사도 순으로 청크를 반환한다. 기본 5개, 최대 100개이며 같은 공지의 청크가 여러 개 나올 수 있다.
- BE가 아직 정수 ID를 발급하지 않은 공지는 임베딩할 수 있지만 검색에서 제외한다. 답변의 notice_ids에는 Hit.analysis_id를 쓴다. 본문 URL은 notice_url, 첨부 등 실제 근거 URL은 source_url, 페이지·섹션은 locator에 담는다.
- 임베딩 모델을 교체하면 새 모델 이름으로 전체 청크를 다시 임베딩한다. 기존 모델과 다른 벡터 공간을 공유하지 않는다.

## 검증

README의 로컬 테스트 명령을 사용한다. 통합 테스트는 로컬 ai_test의 일회용 계정으로 임시 DB를 만들고 종료 시 해당 DB만 삭제한다. 테스트 계정에 CREATEDB와 vector 확장 설치 권한이 필요하다. tests/fixtures/database.sql은 합성 입력과 호환성 검사용 테이블만 포함한다. 운영 마이그레이션으로 사용하지 않는다.
