# BE와 AI 서버 연동

[BE RagClient](https://github.com/4factorial/BE/blob/43be70006ed8c8a63e983d02685c909f4ec9f77a/app/services/rag_client.py)의 함수 서명을 기준으로 작성했다.
외부 심사용 `POST /api/chat`은 BE가 제공한다. AI는 내부 요청을 받는다.
BE의 `RagClient`는 답변 API를 호출한다. 공지 분석과 검색은 AI 내부에서 제공한다.

| 내부 경로 | BE 메서드 | 현재 동작 |
| --- | --- | --- |
| GET /health | 없음 | 프로세스가 동작하면 200. 모델 준비 여부는 검사하지 않는다. |
| GET /v1/health/database | 내부 상태 확인 | Bearer 인증 후 DB와 pgvector 조회 가능 여부 확인. 미설정 또는 장애 시 503 |
| POST /v1/embeddings | 내부 임베딩 | 로컬 또는 OpenRouter 임베딩 벡터 반환 |
| POST /v1/search | 내부 근거 검색 | [질문별 검색 전략과 반환 필드](retrieval.md) |
| POST /v1/reason | 내부 계산 | [날짜·숫자 계산과 복수 문서 추론](reasoning.md) |
| POST /v1/answer | answer | [로컬 Gemma 또는 확정 계산값으로 답변한다.](answer-generation.md) 기본 설정은 비활성 상태다. |
| POST /v1/analyze | analyze | 기본 규칙 분석기로 공지 정보 추출 |

모든 POST 요청은 JSON 본문을 사용한다. `/v1` 경로는 `Authorization: Bearer <AI_API_KEY>` 헤더를 사용한다. 내부망 또는 HTTPS로 연결한다. 앱 로그에는 경로, 상태 코드, 처리 시간과 오류 종류를 남긴다. 모델 응답을 받으면 제공자, 토큰 수, 비용과 산정 방식도 기록한다. URL에 키나 질문을 넣지 않는다.

## 임베딩

내부 임베딩 클라이언트는 `POST /v1/embeddings`에 AI 서버의 인증 키와 같은 모델명을 사용한다.

```json
{"model":"Qwen/Qwen3-Embedding-0.6B","input":["장학금 모집 안내","도서관 운영 안내"]}
```

응답에는 `object="list"`, `model`, `data`가 있다. 각 항목에 `object="embedding"`, 0부터 시작하는 `index`, 1,024개 실수 배열 `embedding`을 담는다. 빈 입력 배열은 허용하지 않는다. 요청당 1~64개, 각 문자열은 양 끝 공백 제거 후 1~8,192자다. 서버는 질문과 문서를 구분하지 않으며 별도 검색 지시문을 붙이지 않는다. 로컬 Qwen3는 앞 512토큰까지 처리한다. [외부 임베딩](retrieval-provider.md)에서는 모델명으로 `baai/bge-m3`를 사용하고, 제공자 오류 시 503을 반환한다. 서로 다른 모델로 만든 벡터는 같은 차원이어도 분리해서 저장한다.

## 답변

BE의 `AI_BASE_URL`에는 `/v1`까지 포함하고 두 서버에 같은 `AI_API_KEY`를 설정한다. 예를 들어 BE가 `http://127.0.0.1:8001/v1`에 `/answer`를 붙이면 AI의 `POST /v1/answer`로 연결된다.

대화방 첫 질문과 후속 질문마다 `board`를 지정할 수 있다. 심사용 `POST /api/chat`은 게시판 선택값을 보내지 않는다.

| 요청의 `board` | 처리 |
| --- | --- |
| `"general"` | 일반공지로 제한한다. |
| `"academic"` | 학사공지로 제한한다. |
| 생략 또는 `null` | 게시판을 지정하지 않는다. 기존 검색 정책은 질문에 명시된 범위를 해석할 수 있다. |
| `"all"`, 빈 문자열 등 그 외 값 | 답변 서비스를 호출하기 전에 422를 반환한다. |

답변 서비스는 `RagService.answer(question, today, board=None)`을 구현한다. 선택값을 받으면 `ReasonRequest` 또는 `SearchRequest`에 그대로 넘긴다. 명시한 게시판이 질문 문구보다 우선하며 보완 검색과 출처 선택에도 같은 범위를 적용한다. 생략과 `null`은 기존 두 인자 호출을 유지한다.

모델 선택은 AI 서버의 환경변수로만 제어한다. OpenRouter 키는 BE에 전달하지 않는다.

인증된 요청에 답변 서비스가 연결되지 않았으면 503(`rag_not_configured`)을 반환한다. 답변 생성은 [실행 설정](answer-generation.md)에 따라 활성화한다. 근거가 부족하면 200과 빈 `notice_ids`를 반환한다.

```json
{"question":"장학금 신청은 언제까지야?","today":"2026-12-30","board":"academic"}
```

```json
{"answer":"12월 31일 오후 1시까지 신청할 수 있습니다.","notice_ids":[17]}
```

질문은 양 끝 공백 제거 후 1~1,000자다. BE가 한국 시간 기준 날짜를 보낸다. 당일 시각 비교를 위한 입력은 아직 정하지 않았다. `notice_ids`에는 BE의 `public.notice_analyses.id`를 넣는다. BE가 원문 URL 조회와 시간 측정을 담당한다. 근거가 없으면 빈 배열을 반환한다. 위 응답은 가상 사례다.

## 공지 분석

[구조화 기준과 일괄 분석 방법](notice-analysis.md)을 참고한다. 이 API는 결과만 반환하며 DB에 저장하지 않는다.

```json
{"title":"가상 장학금 모집","body":"12월 31일 13시 마감","posted_date":"2026-12-29","attachment_text":null}
```

```json
{
  "category":"장학",
  "application_start_at":null,
  "application_start_has_time":false,
  "application_end_at":"2026-12-31T13:00:00+09:00",
  "application_end_has_time":true,
  "target":null,
  "application_method":null
}
```

첨부 텍스트는 생략할 수 있다. 확인하지 못한 값은 null로 둔다. 날짜가 있으면 시간대가 포함된 ISO 8601로 전달하고 원문에 시각이 명시됐을 때만 해당 시간 플래그를 true로 둔다.

## 오류와 구현 교체

- 400은 설정과 다른 모델명, 401은 인증 실패, 422는 요청 형식 오류다.
- 502는 벡터 개수·차원·값 또는 응답 형식 오류다. 503은 설정 누락, 미연결 기능, 모델 실행 실패를 뜻한다.
- BE는 실패 응답을 정상 결과로 해석하지 않도록 `raise_for_status()`를 호출한다. 현재 BE는 실패 시 재시도 안내와 빈 출처 목록을 반환한다.
- `app.providers`의 `RagService`와 `Encoder`를 구현해 `create_app(rag=..., encoder=...)`으로 주입한다. CI에서는 합성 입력과 테스트용 구현을 사용한다.
