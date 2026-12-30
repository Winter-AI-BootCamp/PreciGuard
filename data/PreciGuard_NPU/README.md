# NPU 연동용 공통 원본 · 7차와 8차 공용

Python에서 python -B load_npu.py 로 스키마를 확인한다. 출력은 실제 첫 사례를 직렬화한 입력 테스트다. 조회 성능이나 NPU 생성 결과를 뜻하지 않는다. API 키와 모델은 포함하지 않는다.

- 기존 모의 사례 자리에 cases.jsonl의 객체를 그대로 넣는다. case_id, situation, precip_type(rain/snow), depth_cm(미확인은 null), response, source 여섯 필드다.
- rules.jsonl은 92건의 별도 법령·지침·당시 운영자료다. rule_id, text, scope, source로 구성한다. 사례에 합치지 않는다. index.jsonl은 검색용 파생 자료다. group과 key로 원문을 찾는다. 학습용 정답을 넣지 않는다.
- 즉시 입력 확인은 load_npu.pack('CASE-001')['case']로 한다. 실전에서 검증된 ID만 pack()에 넘긴다. 사례, 지침이 없는 쪽은 null이다. 두 쪽 모두 null이면 생성을 중단한다.
- 검토용 분류표와 근거 검토 기록도 포함했다. 지침 전부를 일괄 허용하지 않는다. 과거 지시, 실제 시행, 공식 자료의 적용 조건을 분리한다. 출력에서 출처와 적용 범위를 유지한다. 현장 통제 명령 생성이나 자동 발령 기능은 없다.
- 이 압축은 원문과 입력 확인 도구다. 전체 검색 및 검증은 별도 버전의 실행 ZIP을 사용한다. 기존 ChromaDB를 쓰면 중복 적재하지 않는다.
