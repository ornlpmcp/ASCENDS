# TODO

> Moved: every item below is now tracked in [ROADMAP.md](ROADMAP.md) (2026-12-12). Add new work there, not here.

- [→] 설치 단순화: Windows/macOS 초보자용 빠른 실행 가이드 + Gatekeeper/SmartScreen 안내 정리. → `P5-02`
- [→] Portable 배포 검증: Windows/macOS self-contained bundle을 깨끗한 머신에서 더블클릭 실행 테스트. → `P5-01`
- [→] GUI/domain 경계 정리: `gui_correlation_routes.py`의 correlation 계산 로직을 core로 승격해 CLI와 공유. → `P1-15`
- [→] Neural Network 옵션 추가 검토: `MLPRegressor/MLPClassifier`를 기본모델이 아닌 선택형으로 도입하고 성능/안정성 비교. → `Backlog: Neural network option`
- [→] Hyperparameter tuning 도입: Quick/확장 검색 전략 설계 + Optuna(advanced) 검토. → `Backlog: Hyperparameter tuning`
- [→] 번들 용량 최적화: `dist` 중복 산출물 정리 규칙 + 용량 목표치(압축본 기준) 설정. → `P5-03`
- [→] Classification CLI 예측 옵션: `--with-proba` 추가(모델이 `predict_proba` 지원 시 확률 컬럼 출력). → `P3-05`
- [→] UI refresh pass: Correlation/Train/Predict 전체 시각 개선(레이아웃/타이포/간격/컴포넌트 일관성). → `P2-10`
- [→] Frontend 개선 PoC 확장: FastAPI + TypeScript + Tailwind 경로를 기존 UI에 단계적으로 적용(Next.js 제외). → `P2-14 / P5-04`
